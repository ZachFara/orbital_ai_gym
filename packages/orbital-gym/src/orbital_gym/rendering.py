"""Pygame renderer for OrbitalEnv.

Design notes:
- The camera is Auto by default: it eases between a rocket-following view
  (rocket a little below center; a few km wide low over any body) and a
  whole-planet "map view" once the apoapsis leaves the atmosphere. The zoom
  snaps to discrete levels with hysteresis and eases to each, so nothing
  lurches. In human mode any wheel, drag or +/- takes manual control (drag
  pans, wheel zooms about the cursor) and F glides back to the rocket;
  rgb_array always stays Auto.
- The atmosphere is drawn as concentric shells fading from sky blue to space
  black, so ascent reads as climbing through layers, and the planet gets a
  blue halo in map view. Stars live behind everything.
- The rocket is a real two-stage silhouette that shrinks gently as the view
  widens and visibly loses its booster at staging.
- When the current trajectory is an ellipse, it is drawn KSP-style with Ap/Pe
  markers.
- rgb_array mode draws to a plain Surface and never opens a window, so it
  works headless (tests, video capture) without a display.
- Secondary bodies are the env's `bodies` list of `CelestialBody` objects
  (ToMoon's moon; ToMars's star and target). Inside a body's sphere of
  influence the map view re-centres on it; once the rocket leaves the
  planet's own sphere in a star system, the view becomes a system view
  centred on the star with the planets' orbit circles.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from .bodies import CelestialBody
from .guidance import Guidance
from .kinematics import impact_point, wrap_pi
from .simulation import Simulation
from .state import FlightState
from .terrain import relief_amplitude, ridge_height, seed_of
from .vehicle_art import build_vehicle, draw_stage, plume

if TYPE_CHECKING:
    import pygame

Color = tuple[int, int, int]
Pt = tuple[float, float]
Cam = tuple[float, float, float]  # centre x, centre y, pixels per metre
View = tuple[float, float, float, float]  # centre x, centre y, half-width m, rotation
Soi = tuple[str, float, float, float, float, CelestialBody | None]
OrbitPath = tuple[list[Pt], Pt, Pt, float, float]  # points, Pe, Ap, Pe alt, Ap alt

W, H = 960, 720
MIN_ROCKET_PX = 22.0  # the stack is never drawn shorter than this; the ship marker rings it
ZOOM_STEP = 1.25  # per key press, wheel notch or button click (manual camera)
SPAN_MIN = 30.0  # manual view half-width floor, m
LADDER_RATIO = 2.0  # auto zoom levels: base x 2^k (view half-width, m)
MIN_BASE = 40.0  # smallest auto half-width, m
CLOSE_K = 5.0  # the closest auto view is this many vehicle lengths wide (each side)
ROT_ALT = 15_000.0  # below this height over a body the view turns so local up is screen-up
SPAN_STEP = 0.04, 0.15  # auto zoom: largest per-frame change of log(span), out and in
LOOKAHEAD = 20.0  # s of descent the auto close-up anticipates
GLIDE = 0.15  # per-frame share of the way F glides back to the rocket

SPACE = (5, 7, 16)
SKY = (96, 154, 209)
STAR = (120, 126, 148)
GROUND = (56, 80, 58)
GROUND_DARK = (44, 62, 46)
GROUND_EDGE = (116, 146, 116)
PAD = (150, 152, 160)
PAD_DARK = (96, 98, 106)
SPACE_LINE = (96, 118, 190)
TRAIL = (110, 205, 215)
ORBIT_PATH = (168, 156, 235)
BODY = (232, 234, 240)
BODY_SHADE = (176, 182, 196)
BOOSTER = (196, 200, 210)
MOON_SITE = (255, 214, 110)
MARS_SKY = (208, 162, 130)
# surface palettes (ground, ridge shade, rim), as in the browser viewer
PAL_PLANET = (GROUND, GROUND_DARK, GROUND_EDGE)
PAL_MOON = ((128, 132, 144), (98, 102, 114), (184, 190, 204))
PAL_MARS = ((112, 62, 44), (88, 48, 36), (222, 156, 120))
WARM = (255, 190, 80)
SUN = (255, 214, 96)
SUN_GLOW = (120, 96, 40)
SYSTEM_ORBIT = (70, 80, 110)
INTERSTAGE = (60, 64, 78)
FLAME_OUT = (255, 140, 40)
FLAME_IN = (255, 224, 120)
TEXT = (214, 220, 235)
TEXT_DIM = (178, 186, 206)
BAR_BG = (40, 45, 60)
FUEL = (118, 200, 122)
THROTTLE = (255, 170, 70)
GOOD = (98, 200, 120)
BAD = (235, 100, 90)
ACCENT = (120, 170, 255)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _mix(c1: Color, c2: Color, t: float) -> Color:
    return (
        round(_lerp(c1[0], c2[0], t)),
        round(_lerp(c1[1], c2[1], t)),
        round(_lerp(c1[2], c2[2], t)),
    )


def _fmt(x: float, nd: int = 0, sign: bool = False) -> str:
    """Fixed-point text that never shows a negative zero ("-0.0", "+0")."""
    v = round(x, nd)
    if v == 0:
        v = 0.0
    return format(v, f"{'+' if sign and v else ''}.{nd}f")


def _km(metres: float) -> str:
    """Distance in km, one decimal only when it is small enough to matter."""
    return f"{_fmt(metres / 1000, 1 if abs(metres) < 10_000 else 0)} km"


def _free_spot(rect: Any, taken: list[Any], step: int | None = None) -> Any:
    """`rect`, or a copy nudged up or down to clear every rect in `taken`;
    None when nothing close by is free (the label is then skipped)."""
    step = step or rect.height
    for k in (0, 1, -1, 2, -2):
        r = rect.move(0, k * step)
        if r.collidelist(taken) < 0:
            return r
    return None


class Renderer:
    def __init__(self, sim: Simulation, mode: str, fps: int = 30) -> None:
        import pygame

        self.pg = pygame
        self.sim = sim
        self.mode = mode
        self.fps = fps
        self.state = sim.flight_state(site_angle=None, termination=None)  # replaced by every draw()
        # orbit circles around the star: the planet's own orbit, then each body's
        self.system_orbit_radii: list[float] = (
            []
            if sim.frame is None
            else [sim.frame.radius] + [b.rails.radius for b in sim.bodies if b.rails is not None]
        )
        self.info: dict[str, Any] = {}
        self.trail: list[Pt] = []
        pygame.font.init()
        self.font_huge = pygame.font.Font(None, 52)  # altitude and speed
        self.font_big = pygame.font.Font(None, 34)
        self.font_obj = pygame.font.Font(None, 30)  # the objective line
        self.font = pygame.font.Font(None, 24)  # detail rows
        self.font_small = pygame.font.Font(None, 20)  # map labels, bar labels
        self.surf = pygame.Surface((W, H))
        self.window: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        if mode == "human":
            pygame.init()
            pygame.display.set_caption("TwoStageToOrbit")
            self.window = pygame.display.set_mode((W, H))
            self.clock = pygame.time.Clock()

        rng = random.Random(7)
        self.stars = [
            (rng.uniform(0, W), rng.uniform(0, H), rng.choice((1, 1, 1, 2))) for _ in range(130)
        ]
        self._art = build_vehicle(sim.rocket)
        # the closest auto view: a few vehicle lengths, so the lander reads at touchdown
        self._base = max(MIN_BASE, CLOSE_K * self._art.length_from(len(self._art.stages) - 1))
        self._rot_a = 0.0  # the Auto camera's own (eased) rotation
        self._span_first = True
        self._rot = 0.0  # view rotation (rad): world turned counter-clockwise on screen
        self.overlays = True  # target arrow and predicted touchdown marker (T toggles)
        self.target_screen: tuple[float, float, bool] | None = None  # x, y, off-screen edge?
        self.impact_screen: tuple[float, float, float] | None = None  # x, y, miss m
        self._cut: int | None = None  # trail length at the last mission phase change
        self._phase: Any = None
        self._glow = 0.0  # reentry glow, 0..1
        self._fx = pygame.Surface((W, H), pygame.SRCALPHA)  # translucent trail / glow layer
        self._span: float | None = None  # smoothed view half-width, m
        self.blend = 0.0  # smoothed rocket-view -> map-view factor
        self._fblend = 0.0  # smoothed planet-focus -> moon-focus factor
        self._level: int | None = None  # current auto zoom level (ladder index)
        self.auto = True  # automatic camera; any manual zoom or pan turns it off
        self._gliding = False  # F pressed: easing back to the auto framing
        self._drag = False
        self._auto_cam: View = (0.0, 0.0, MIN_BASE, 0.0)
        self._view: View = self._auto_cam
        _ = ()  # (both start at cx, cy, half-width m, rotation)  # cx, cy, half-width m, rotation
        self.marker: tuple[float, float] | None = None  # off-screen rocket arrow, if drawn
        self._taken: list[pygame.Rect] = []  # screen rects of this frame's labels and HUD panels

    # --- camera ---------------------------------------------------------------

    def _bodies(self) -> list[CelestialBody]:
        """The env's secondary `CelestialBody` objects (none for the pure
        launch-planet missions)."""
        return list(self.sim.bodies)

    def _soi(self) -> Soi:
        """The body whose sphere of influence the rocket is in:
        (name, center_x, center_y, mu, body_radius, body). Secondary bodies
        win over the planet (smallest sphere first); a star counts only once
        the rocket has left the planet's own sphere; `body` is None for the
        launch planet."""
        sim, fs = self.sim, self.state
        if fs.soi == "planet":
            return "planet", 0.0, 0.0, sim.planet.mu, sim.planet.radius, None
        body = next(b for b in self._bodies() if b.name == fs.soi)
        bx, by = body.position(fs.time)
        return body.name, bx, by, body.mu, body.radius, body

    def _system_span(self) -> float:
        """Half-width of the whole-system view: the widest orbit around the star."""
        radii = list(self.system_orbit_radii)
        return 1.05 * max(radii) if radii else 0.0

    def _auto_camera(self) -> View:
        """The automatic framing: (centre x, centre y, half-width m). The span
        snaps to a ladder of levels (hysteresis) and eases to each new level,
        so the view zooms in calm steps instead of tracking altitude."""
        sim = self.sim
        fs = self.state
        p = sim.planet
        c = p.space_altitude
        alt = max(0.0, fs.altitude)
        peri, apo = fs.periapsis, fs.apoapsis
        apo_eff = min(apo if math.isfinite(apo) else 3.0 * p.radius, 3.0 * p.radius)

        # Pull out to the whole-planet map view only once the trajectory is
        # (nearly) orbital -- periapsis above the ground -- or genuinely high.
        # Blending on apoapsis would yank the camera out mid-ascent.
        blend_t = max(
            0.0,
            min(1.0, (peri + 0.15 * c) / (0.6 * c)),
            min(1.0, (alt - 0.9 * c) / (1.8 * c)),
        )
        alt_local = alt  # height over the body the rocket is nearest to
        span_map = 1.15 * (p.radius + max(apo_eff, c))
        upx, upy = fs.x, fs.y  # "up" for the rocket view's framing bias

        # KSP-style: inside a moon's or planet's SOI the map view re-centers on
        # it. Low over its surface the view is the rocket close-up instead
        # (a few km wide), whatever the body. The focus factor is smoothed so
        # crossing the boundary glides instead of jumping.
        soi, sx, sy, _, soi_body_r, body = self._soi()
        mx, my = sx, sy
        if body is not None and body.kind != "star":
            d = math.hypot(fs.x - mx, fs.y - my)
            alt_local = max(0.0, d - soi_body_r)
            blend_t = max(0.0, min(1.0, (alt_local - 0.03 * soi_body_r) / (0.12 * soi_body_r)))
            span_map = 1.15 * (soi_body_r + max(alt_local, 0.35 * soi_body_r))
            upx, upy = fs.x - mx, fs.y - my
        elif body is not None:
            # system view: the star at the centre, wide enough for the
            # widest orbit and for wherever the rocket has got to
            blend_t = 1.0
            d = math.hypot(fs.x - mx, fs.y - my)
            span_map = 1.15 * max(d, self._system_span())
        # frame where the rocket will be in ~20 s when it is coming down, so
        # the close-up is in place before touchdown rather than after it
        vx, vy = fs.vx, fs.vy
        if body is not None and body.kind != "star":
            bvx, bvy = body.velocity(fs.time)
            vx, vy = vx - bvx, vy - bvy
        vr = (upx * vx + upy * vy) / (math.hypot(upx, upy) or 1.0)
        alt_view = max(0.0, alt_local + LOOKAHEAD * min(vr, 0.0))
        close = max(self._base, CLOSE_K * self._art.length_from(fs.stage))
        span_rocket = close + 1.2 * alt_view  # the closest view at touchdown and on the pad
        want_f = 1.0 if body is not None else 0.0
        if self._span is None:
            self._fblend = want_f  # first frame ever: start converged
            self.focus_name = soi
        elif getattr(self, "focus_name", soi) != soi and soi != "planet":
            self._fblend = 0.0  # new focus body: glide out from the planet view
            self.focus_name = soi
        else:
            self._fblend += (want_f - self._fblend) * 0.06
            if soi != "planet":
                self.focus_name = soi
        fx, fy = self._fblend * mx, self._fblend * my

        d_focus = math.hypot(fs.x - fx, fs.y - fy)
        rate = 0.08 if blend_t > self.blend else 0.2  # in to the close-up faster than out
        self.blend = blend_t if self._span is None else self.blend + (blend_t - self.blend) * rate
        # never let the blend geometry push the rocket off-screen
        # geometric mix: a blend that has nearly decayed must not leave km of slack
        want = max(
            span_rocket ** (1 - self.blend) * span_map**self.blend, 1.9 * self.blend * d_focus
        )
        level = self._ladder(want)
        if self._span is None:
            self._span = level
        else:
            step = max(-SPAN_STEP[1], min(SPAN_STEP[0], 0.12 * math.log(level / self._span)))
            self._span *= math.exp(step)

        m = self.blend
        un = math.hypot(upx, upy) or 1.0
        bias = (0.18 + 0.12 * max(0.0, 1.0 - alt_local / 5000.0)) * self._span * (1.0 - m)
        cx = _lerp(fs.x + upx / un * bias, fx, m)
        cy = _lerp(fs.y + upy / un * bias, fy, m)
        # low over a body: turn the view so its local vertical is screen-up
        near = alt_local < ROT_ALT and self.blend < 0.5 and (body is None or body.kind != "star")
        rot_t = math.pi / 2 - math.atan2(upy, upx) if near else 0.0
        self._rot_a = (
            rot_t
            if self._span_first
            else self._rot_a
            + (0.05 + 0.1 * max(0.0, 1.0 - alt_local / 3000.0)) * wrap_pi(rot_t - self._rot_a)
        )
        self._span_first = False
        return cx, cy, self._span, self._rot_a

    def _ladder(self, want: float) -> float:
        """The zoom level (half-width m) covering `want`: it widens as soon as
        `want` outgrows the current level, and narrows only once `want` has
        fallen well inside the next level down."""
        k = max(0, math.ceil(math.log(want / self._base, LADDER_RATIO) - 1e-9))
        cur = self._level
        if cur is None or k > cur or want < self._base * LADDER_RATIO ** (cur - 1) * 0.9:
            self._level = cur = k
        return self._base * LADDER_RATIO**cur

    def _camera(self) -> Cam:
        """(centre x, centre y, pixels per metre). Auto follows `_auto_camera`
        (which keeps updating under manual control, so F has somewhere to
        glide to). Manual -- human mode only -- shows the user's own centre and
        span; `F` eases it back to the automatic framing."""
        acx, acy, aspan, arot = self._auto_camera()
        self._auto_cam = (acx, acy, aspan, arot)
        if self.mode != "human" or self.auto:
            self._view = self._auto_cam
        elif self._gliding:
            cx, cy, span, rot = self._view
            cx, cy = _lerp(cx, acx, GLIDE), _lerp(cy, acy, GLIDE)
            span = span * math.exp(GLIDE * math.log(aspan / span))
            rot += GLIDE * wrap_pi(arot - rot)
            self._view = (cx, cy, span, rot)
            if math.hypot(cx - acx, cy - acy) < 0.02 * aspan and abs(math.log(span / aspan)) < 0.02:
                self.auto, self._gliding = True, False
        self._rot = self._view[3]
        return self._view[0], self._view[1], (W / 2) / self._view[2]

    @property
    def view_span(self) -> float:
        """Half-width of the view (m)."""
        return self._view[2]

    # --- manual control ---------------------------------------------------------

    def _span_max(self) -> float:
        """The widest manual view: the whole star system, or the planet and
        its moon with room around them."""
        t = self.state.time
        reach = [1.3 * (math.hypot(*b.position(t)) + b.radius) for b in self._bodies()]
        return max([self._system_span(), 8.0 * self.sim.planet.radius, *reach])

    def _go_manual(self) -> None:
        if self.auto:
            self.auto = False
            self._view = self._auto_cam
        self._gliding = False

    def _zoom_at(self, factor: float, pos: Pt) -> None:
        """Zoom in by `factor` keeping the world point under `pos` fixed."""
        self._go_manual()
        *_, span, rot = self._view
        wx, wy = self._world_at(self._view, pos)
        span = max(SPAN_MIN, min(self._span_max(), span / factor))
        dx, dy = self._world_at((0.0, 0.0, span, rot), pos)  # offset of `pos` from the centre
        self._view = (wx - dx, wy - dy, span, rot)

    @staticmethod
    def _world_at(view: View, pos: Pt) -> Pt:
        """The world point under screen position `pos` for a view (cx, cy, span, rot)."""
        cx, cy, span, rot = view
        ppm = (W / 2) / span
        rx, ry = (pos[0] - W / 2) / ppm, -(pos[1] - H / 2) / ppm
        c, s = math.cos(rot), math.sin(rot)
        return cx + rx * c + ry * s, cy - rx * s + ry * c

    def focus_rocket(self) -> None:
        """Glide back to the rocket and turn Auto back on."""
        if not self.auto:
            self._gliding = True

    def _buttons(self) -> list[tuple[str, pygame.Rect, float | None]]:
        """The on-screen buttons: (label, rect, action); action is a zoom
        factor, or None for "focus rocket"."""
        pg = self.pg
        x, y, s = W - 44, H - 118, 30
        return [
            ("+", pg.Rect(x, y, s, s), ZOOM_STEP),
            ("-", pg.Rect(x, y + s + 6, s, s), 1.0 / ZOOM_STEP),
            ("F  focus rocket", pg.Rect(W - 150, y + 2 * (s + 6), 136, s), None),
        ]

    def _on_key(self, key: int) -> bool:
        """A key press: zoom, focus or the overlay toggle; False for any other key."""
        pg = self.pg
        if key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
            self._zoom_at(ZOOM_STEP, (W / 2, H / 2))
        elif key in (pg.K_MINUS, pg.K_KP_MINUS):
            self._zoom_at(1.0 / ZOOM_STEP, (W / 2, H / 2))
        elif key in (pg.K_f, pg.K_0, pg.K_KP0):
            self.focus_rocket()
        elif key == pg.K_t:
            self.overlays = not self.overlays
        else:
            return False
        return True

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Camera input from a pygame event: + / = / keypad + and - / keypad -
        zoom (about the screen centre), the mouse wheel zooms about the cursor,
        a left-drag pans, F or the "focus rocket" button glides back to the
        rocket. Any zoom or pan switches Auto off. Returns whether the event
        was consumed. In human mode `draw()` reads the mouse events and the
        zoom/focus keys itself, so every entry point gets them; scripts that
        drain the queue (fly_manual) may forward every event here too."""
        pg = self.pg
        if event.type == pg.KEYDOWN:
            return self._on_key(event.key)
        if event.type == pg.MOUSEWHEEL:
            pos = getattr(event, "pos", None) or pg.mouse.get_pos()
            self._zoom_at(ZOOM_STEP if event.y > 0 else 1.0 / ZOOM_STEP, pos)
            return True
        if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            for _label, rect, action in self._buttons():
                if rect.collidepoint(event.pos):
                    if action is None:
                        self.focus_rocket()
                    else:
                        self._zoom_at(action, (W / 2, H / 2))
                    return True
            self._drag = True
            return True
        if event.type == pg.MOUSEBUTTONUP and event.button == 1:
            self._drag = False
            return True
        if event.type == pg.MOUSEMOTION and self._drag and (event.rel[0] or event.rel[1]):
            self._go_manual()
            cx, cy, span, rot = self._view
            # the content follows the mouse: move the centre by the world offset of the drag
            dx, dy = self._world_at(
                (0.0, 0.0, span, rot), (W / 2 + event.rel[0], H / 2 + event.rel[1])
            )
            self._view = (cx - dx, cy - dy, span, rot)
            return True
        return False

    def _draw_controls(self) -> None:
        pg = self.pg
        for label, rect, action in self._buttons():
            dim = action is None and self.auto
            pg.draw.rect(self.surf, BAR_BG, rect, border_radius=5)
            pg.draw.rect(self.surf, BAR_BG if dim else TEXT_DIM, rect, width=1, border_radius=5)
            font = self.font_big if action is not None else self.font_small
            t = font.render(label, True, TEXT_DIM if dim else TEXT)
            self.surf.blit(
                t, (rect.centerx - t.get_width() / 2, rect.centery - t.get_height() / 2 + 1)
            )
        if not self.auto:
            t = self.font_big.render("MANUAL", True, THROTTLE)
            self.surf.blit(t, (14, H - 14 - t.get_height()))

    def _edge_arrow(
        self,
        x: float,
        y: float,
        color: Color,
        text: str,
        inset: float = 24,
        outside: float | None = None,
    ) -> Pt | None:
        """An arrow at the screen edge pointing at the screen position (x, y)
        when it lies outside the inset screen, with `text` beside it; returns
        the arrow's position, or None when (x, y) is on screen."""
        o = inset if outside is None else outside
        if o <= x <= W - o and o <= y <= H - o:
            return None
        dx, dy = x - W / 2, y - H / 2
        t = min((W / 2 - inset) / max(abs(dx), 1e-9), (H / 2 - inset) / max(abs(dy), 1e-9))
        px, py = W / 2 + dx * t, H / 2 + dy * t
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        tip = (px + ux * 12, py + uy * 12)
        a = (px - ux * 8 - uy * 8, py - uy * 8 + ux * 8)
        b = (px - ux * 8 + uy * 8, py - uy * 8 - ux * 8)
        self.pg.draw.polygon(self.surf, color, [tip, a, b])
        img = self.font_small.render(text, True, color)
        r = img.get_rect(center=(px - ux * 22 - ux * img.get_width() / 2, py - uy * 22))
        r.clamp_ip(self.surf.get_rect().inflate(-6, -6))
        self.surf.blit(img, r)
        return px, py

    def _draw_marker(self, cam: Cam) -> None:
        """An arrow at the screen edge pointing at the rocket when it is out of view."""
        fs = self.state
        x, y = self._to_screen(fs.x, fs.y, cam)
        away = _km(math.hypot(fs.x - cam[0], fs.y - cam[1]))
        self.marker = self._edge_arrow(x, y, ACCENT, f"rocket {away}", outside=0)

    def _to_screen(self, x: float, y: float, cam: Cam) -> Pt:
        cx, cy, ppm = cam
        dx, dy = x - cx, y - cy
        c, s = math.cos(self._rot), math.sin(self._rot)
        return ((dx * c - dy * s) * ppm + W / 2, -(dx * s + dy * c) * ppm + H / 2)

    def _on_screen(self, pt: Pt, margin: float = 2000.0) -> bool:
        return -margin <= pt[0] <= W + margin and -margin <= pt[1] <= H + margin

    def _draw_runs(self, pts: Sequence[Pt], color: Color, cam: Cam) -> None:
        """Polyline of world points, split into on-screen runs (no clamping)."""
        run: list[Pt] = []
        for x, y in pts:
            s = self._to_screen(x, y, cam)
            if self._on_screen(s):
                run.append(s)
            else:
                if len(run) > 1:
                    self.pg.draw.aalines(self.surf, color, False, run)
                run = []
        if len(run) > 1:
            self.pg.draw.aalines(self.surf, color, False, run)

    # --- world layers -----------------------------------------------------------

    def _surface_angles(
        self, cam: Cam, radius: float, extra: float = 0.0, origin: Pt = (0.0, 0.0)
    ) -> Pt:
        cx, cy, ppm = cam
        cx, cy = cx - origin[0], cy - origin[1]
        if math.hypot(cx, cy) < 1.0:
            ang0 = math.atan2(self.state.y - origin[1], self.state.x - origin[0])
        else:
            ang0 = math.atan2(cy, cx)
        half = 1.5 * max(W, H) / ppm / radius + extra
        return ang0, min(math.pi, half)

    def _fill_below(
        self,
        radius: float,
        color: Color,
        cam: Cam,
        edge: Color | None = None,
        origin: Pt = (0.0, 0.0),
    ) -> None:
        """Fill everything at or below `radius` from `origin` (the planet
        centre unless given), also when the disc is far bigger than the screen."""
        pg = self.pg
        ppm = cam[2]
        r_px = radius * ppm
        ox, oy = origin
        if r_px < 1.3 * max(W, H):
            center = self._to_screen(ox, oy, cam)
            pg.draw.circle(self.surf, color, center, r_px)
            if edge:
                pg.draw.circle(self.surf, edge, center, r_px, width=2)
            return
        ang0, half = self._surface_angles(cam, radius, origin=origin)
        n = 72
        pts = [
            self._to_screen(ox + radius * math.cos(a), oy + radius * math.sin(a), cam)
            for a in (ang0 - half + 2 * half * i / n for i in range(n + 1))
        ]
        pts = [(max(-30000.0, min(30000.0, x)), max(-30000.0, min(30000.0, y))) for x, y in pts]
        # reach below the screen even when the arc itself is far above it
        d_cam = math.hypot(cam[0] - ox, cam[1] - oy)
        inner = max(0.05 * radius, min(radius - 8.0 * (W / ppm), d_cam - 2.0 * max(W, H) / ppm))
        lo = [
            self._to_screen(ox + inner * math.cos(a), oy + inner * math.sin(a), cam)
            for a in (ang0 + half, ang0 - half)
        ]
        lo = [(max(-30000.0, min(30000.0, x)), max(-30000.0, min(30000.0, y))) for x, y in lo]
        pg.draw.polygon(self.surf, color, pts + lo)
        if edge:
            pg.draw.aalines(self.surf, edge, False, pts)

    def _surface_bodies(self) -> list[dict[str, Any]]:
        """Every body with a surface to draw: the launch planet (its pad at
        angle pi/2) and the secondary bodies, each as a dict of origin,
        radius, palette, relief seed, site angle (world) and sky."""
        sim, fs = self.sim, self.state
        p = sim.planet
        out = [
            dict(
                origin=(0.0, 0.0), radius=p.radius, pal=PAL_PLANET, launch=True, body=None,
                seed=seed_of(getattr(p, "name", "planet")), site=math.pi / 2,
                sky=(1.25 * p.space_altitude, SKY),
            )
        ]  # fmt: skip
        for b in self._bodies():
            if b.kind == "star":
                continue
            atmo = b.atmosphere
            site = None if fs.site_angle is None else b.angle(fs.time) + fs.site_angle
            out.append(
                dict(
                    origin=b.position(fs.time), radius=b.radius, launch=False, body=b,
                    pal=self.BODY_PALETTES.get(b.kind, PAL_MOON), seed=seed_of(b.name),
                    site=site,
                    sky=(1.25 * atmo.space_altitude, MARS_SKY) if atmo is not None else None,
                )
            )  # fmt: skip
        return out

    def _draw_surface_body(self, sb: dict[str, Any], cam: Cam) -> None:
        """One body: sky shells, relief behind the horizon, the ground, a
        terminator in map view, then its pad or landing-site flag."""
        pg = self.pg
        ppm = cam[2]
        ox, oy = sb["origin"]
        R = sb["radius"]
        rpx = R * ppm
        top = R + (sb["sky"][0] if sb["sky"] else 0.0)
        center = self._to_screen(ox, oy, cam)
        if not self._on_screen(center, margin=200 + top * ppm):
            return
        if sb["sky"]:
            n = 20
            for i in reversed(range(n)):
                alt = sb["sky"][0] * ((i + 1) / n) ** 1.35
                color = _mix(sb["sky"][1], SPACE, (alt / sb["sky"][0]) ** 0.65)
                self._fill_below(R + alt, color, cam, origin=(ox, oy))
        ground, _dark, edge = sb["pal"]
        if rpx < 3 and not sb["launch"]:
            pg.draw.circle(self.surf, ground, center, 3)  # keep tiny bodies visible
        close = ppm > 0.012 and rpx > 200
        if close:
            self._draw_ridges(sb, cam)
        self._fill_below(R, ground, cam, edge=edge, origin=(ox, oy))
        if 4 < rpx < 450:
            self._shade(center, rpx, (ox, oy))
        if close:
            self._draw_site(sb, cam)
        elif sb["site"] is not None:  # too small for relief: just mark the spot
            s = self._to_screen(ox + R * math.cos(sb["site"]), oy + R * math.sin(sb["site"]), cam)
            if self._on_screen(s, margin=100):
                color = PAD if sb["launch"] else MOON_SITE
                pg.draw.circle(self.surf, color, s, 3 if sb["launch"] else 4)
                self._label("pad" if sb["launch"] else "site", TEXT_DIM, s[0] + 6, s[1] - 6)

    def _light(self, origin: Pt) -> Pt:
        """Unit vector (world) towards the light: the star, else a fixed one."""
        for b in self._bodies():
            if b.kind == "star":
                sx, sy = b.position(self.state.time)
                d = math.hypot(sx - origin[0], sy - origin[1]) or 1.0
                return (sx - origin[0]) / d, (sy - origin[1]) / d
        return -0.6, 0.8

    def _shade(self, center: Pt, rpx: float, origin: Pt) -> None:
        """A terminator across a body's disc (alpha shading), so a moon is not
        a flat grey circle."""
        lx, ly = self._light(origin)
        cr, sr = math.cos(self._rot), math.sin(self._rot)
        lx, ly = lx * cr - ly * sr, lx * sr + ly * cr  # light direction on screen (y up)
        n = int(2 * rpx) + 2
        ax = np.arange(n) - n / 2
        gx, gy = np.meshgrid(ax, ax, indexing="ij")  # gx: screen x, gy: screen y (down)
        u = (gx * lx - gy * ly) / rpx  # +1 on the lit limb, -1 on the dark one
        alpha = np.interp(0.5 * (1.0 - u), [0, 0.5, 0.85, 1.0], [0, 0.05, 0.55, 0.7]) * 255
        alpha[np.hypot(gx, gy) > rpx] = 0
        tile = self.pg.Surface((n, n), self.pg.SRCALPHA)
        tile.fill((0, 0, 12, 0))
        self.pg.surfarray.pixels_alpha(tile)[:] = alpha.astype(np.uint8)
        self.surf.blit(tile, (round(center[0] - n / 2), round(center[1] - n / 2)))

    def _draw_ridges(self, sb: dict[str, Any], cam: Cam) -> None:
        """Two layers of seeded relief behind the horizon (visual only)."""
        ox, oy = sb["origin"]
        R = sb["radius"]
        ang0, half = self._surface_angles(cam, R, origin=(ox, oy))
        amp = relief_amplitude(R)
        a_site = sb["site"] if sb["site"] is not None else math.pi / 2
        pal_dark = sb["pal"][1]
        n = 120

        def scr(r: float, a: float) -> Pt:
            x, y = self._to_screen(ox + r * math.cos(a), oy + r * math.sin(a), cam)
            return max(-30000.0, min(30000.0, x)), max(-30000.0, min(30000.0, y))

        for layer in (1, 0):
            color = _mix(pal_dark, SPACE, 0.25) if layer else pal_dark
            pts: list[Pt] = []
            for i in range(n + 1):
                a = ang0 - half + 2 * half * i / n
                h = ridge_height(sb["seed"], R * wrap_pi(a - a_site), amp, layer, (0.0,))
                pts.append(scr(R + h + (12.0 if layer else 0.0), a))
            pts += [scr(0.995 * R, ang0 + half), scr(0.995 * R, ang0 - half)]
            self.pg.draw.polygon(self.surf, color, pts)

    def _draw_site(self, sb: dict[str, Any], cam: Cam) -> None:
        """The launch pad (a slab and a tower) or the landing-site flag."""
        if sb["site"] is None:
            return
        pg = self.pg
        ox, oy = sb["origin"]
        R = sb["radius"]

        def at(arc_m: float, up_m: float) -> Pt:
            a = sb["site"] + arc_m / R
            r = R + up_m
            return self._to_screen(ox + r * math.cos(a), oy + r * math.sin(a), cam)

        if sb["launch"]:
            deck = [at(-70, 4), at(70, 4), at(70, -24), at(-70, -24)]
            if any(self._on_screen(t, margin=200) for t in deck):
                pg.draw.polygon(self.surf, PAD, deck)
                pg.draw.polygon(
                    self.surf, PAD_DARK, [at(-58, 64), at(-46, 64), at(-46, 4), at(-58, 4)]
                )
        else:
            base, top = at(0, 0), at(0, 9)
            pg.draw.line(self.surf, MOON_SITE, base, top, 2)
            pg.draw.polygon(self.surf, MOON_SITE, [top, at(5, 7), at(0, 5)])

    def _label(self, text: str, color: Color, x: float, y: float) -> None:
        """Blit a map label at (x, y), nudged clear of the labels and HUD
        panels already drawn this frame, or skipped when there is no room."""
        img = self.font_small.render(text, True, color)
        rect = _free_spot(img.get_rect(topleft=(round(x), round(y))), self._taken)
        if rect is not None:
            self.surf.blit(img, rect)
            self._taken.append(rect.inflate(4, 2))

    def _draw_space_line(self, cam: Cam) -> None:
        p = self.sim.planet
        radius = p.radius + p.space_altitude
        ang0, half = self._surface_angles(cam, radius)
        n = max(48, int(half * 200))
        pts = [
            self._to_screen(radius * math.cos(a), radius * math.sin(a), cam)
            for a in (ang0 - half + 2 * half * i / n for i in range(n + 1))
        ]
        for i in range(0, n, 2):  # dashed
            a, b = pts[i], pts[i + 1]
            if self._on_screen(a, margin=100) and self._on_screen(b, margin=100):
                self.pg.draw.aaline(self.surf, SPACE_LINE, a, b)
        # label above the rocket's longitude
        fs = self.state
        ang = math.atan2(fs.y, fs.x)
        lp = self._to_screen(radius * math.cos(ang), radius * math.sin(ang), cam)
        if self._on_screen(lp, margin=-20):
            self._label(
                f"space {p.space_altitude / 1000:.0f} km", SPACE_LINE, lp[0] + 8, lp[1] - 18
            )

    # --- trajectory -------------------------------------------------------------

    def _orbit_limits(
        self, body: CelestialBody | None, body_r: float
    ) -> tuple[float, float, float, float]:
        """For the trajectory conic about `body` (None: the launch planet): the
        rocket's velocity relative to it, the smallest apoapsis worth drawing
        and the radius where the drawn arc stops."""
        fs, sim = self.state, self.sim
        if body is not None and body.kind != "star":
            mvx, mvy = body.velocity(fs.time)
            # any bound orbit about the body is interesting
            return fs.vx - mvx, fs.vy - mvy, 0.05 * body_r, body.soi
        if body is not None:
            svx, svy = body.velocity(fs.time)
            return fs.vx - svx, fs.vy - svy, 0.05 * body_r, 3.0 * self._system_span()
        return fs.vx, fs.vy, 0.3 * sim.planet.space_altitude, 3.2 * sim.planet.radius

    def _orbit_path(self) -> OrbitPath | None:
        """Trajectory conic in the frame of the SOI body, KSP-style: near
        the moon it is moon-relative and drawn around the moon. Bound,
        reasonably-round orbits draw as the full ellipse; hyperbolic and
        near-parabolic paths draw as the arc ahead of the rocket -- an
        arriving lander is hyperbolic relative to the moon right up to the
        capture burn, and it should still see where it is headed."""
        fs = self.state
        _soi_name, bx, by, mu, body_r, body = self._soi()
        rx, ry = fs.x - bx, fs.y - by
        vx, vy, min_apo, r_lim = self._orbit_limits(body, body_r)
        r = math.hypot(rx, ry)
        v2 = vx * vx + vy * vy
        energy = 0.5 * v2 - mu / r
        rv = rx * vx + ry * vy
        ex = ((v2 - mu / r) * rx - rv * vx) / mu
        ey = ((v2 - mu / r) * ry - rv * vy) / mu
        e = math.hypot(ex, ey)
        w = math.atan2(ey, ex)
        h = rx * vy - ry * vx
        p_semi = h * h / mu
        peri_alt = p_semi / (1.0 + e) - body_r if e > 1e-9 else r - body_r
        pe = (bx + (peri_alt + body_r) * math.cos(w), by + (peri_alt + body_r) * math.sin(w))

        if energy < 0.0 and e <= 0.985:
            a = -mu / (2.0 * energy)
            if a * (1.0 + e) - body_r < min_apo:
                return None  # too small to be interesting yet
            pts = []
            for k in range(97):
                nu = 2.0 * math.pi * k / 96
                rr = a * (1.0 - e * e) / (1.0 + e * math.cos(nu))
                pts.append((bx + rr * math.cos(w + nu), by + rr * math.sin(w + nu)))
            return pts, pe, pts[48], peri_alt, a * (1.0 + e) - body_r

        # open conic: sample true anomaly from the rocket forward until the
        # path leaves the SOI (or the map). The world angle is w + sgn*nu,
        # sgn from the angular momentum -- these missions fly westward.
        if e < 1e-9:
            return None
        sgn = 1.0 if h >= 0.0 else -1.0
        nu0 = math.acos(max(-1.0, min(1.0, (p_semi / r - 1.0) / e)))
        if rv < 0.0:
            nu0 = -nu0
        nu_lim = math.acos(max(-1.0, min(1.0, (p_semi / r_lim - 1.0) / e)))
        if e > 1.0:
            nu_lim = min(nu_lim, math.acos(-1.0 / e) - 0.02)
        if nu_lim <= nu0:
            return None
        pts = []
        for k in range(129):
            nu = nu0 + (nu_lim - nu0) * k / 128
            rr = p_semi / (1.0 + e * math.cos(nu))
            if rr < 0.0 or rr > 1.05 * r_lim:
                break
            pts.append((bx + rr * math.cos(w + sgn * nu), by + rr * math.sin(w + sgn * nu)))
            if rr < body_r:
                break  # ends at the surface: no ghost path out the far side
        if len(pts) < 2:
            return None
        return pts, pe, (0.0, 0.0), peri_alt, -1.0

    def _draw_orbit(self, cam: Cam) -> None:
        path = self._orbit_path()
        if path is None:
            return
        pts, pe, ap, peri_alt, apo_alt = path
        self._draw_runs(pts, ORBIT_PATH, cam)
        for pos, alt, name in ((ap, apo_alt, "Ap"), (pe, peri_alt, "Pe")):
            if alt <= 0.0:
                continue
            s = self._to_screen(*pos, cam)
            if self._on_screen(s, margin=-10):
                self.pg.draw.circle(self.surf, ORBIT_PATH, s, 4)
                self._label(f"{name} {alt / 1000:.0f}k", ORBIT_PATH, s[0] + 6, s[1] - 16)

    def _draw_trail(self, cam: Cam) -> None:
        """The flight path, fading with age and dimmed from before the last
        mission phase change (so ascent streaks do not cross the landing)."""
        trail = self.trail
        step = max(1, len(trail) // 1200)
        pts = trail[::step] + trail[-1:]
        n = len(pts)
        if n < 2:
            return
        cut = -1 if self._cut is None else self._cut // step
        fx = self._fx
        fx.fill((0, 0, 0, 0))
        prev: Pt | None = None
        for i, (x, y) in enumerate(pts):
            s = self._to_screen(x, y, cam)
            ok = self._on_screen(s)
            if prev is not None and ok:
                a = 0.06 + 0.9 * (i / n) ** 1.6
                if i <= cut:
                    a *= 0.2
                self.pg.draw.line(fx, (*TRAIL, round(255 * a)), prev, s, 2)
            prev = s if ok else None
        self.surf.blit(fx, (0, 0))

    BODY_PALETTES: ClassVar[dict[str, tuple[tuple[int, int, int], ...]]] = {
        "moon": PAL_MOON,
        "planet": PAL_MARS,
    }

    def _draw_star(self, body: CelestialBody, cam: Cam) -> None:
        """A star, and the orbit circles of the system around it (only when
        the view is wide enough to show them)."""
        fs = self.state
        center = self._to_screen(*body.position(fs.time), cam)
        ppm = cam[2]
        for radius in self.system_orbit_radii:
            r_px = radius * ppm
            if 20 < r_px < 20000 and self._on_screen(center, margin=r_px + 50):
                self.pg.draw.circle(self.surf, SYSTEM_ORBIT, center, r_px, width=1)
        if self._on_screen(center, margin=400):
            r_px = max(4.0, body.radius * ppm)
            self.pg.draw.circle(self.surf, SUN_GLOW, center, r_px * 1.8)
            self.pg.draw.circle(self.surf, SUN, center, r_px)

    def _draw_secondary_bodies(self, cam: Cam) -> None:
        """Every `CelestialBody` the env has: stars with their system orbits,
        moons and planets with their surface, sphere of influence and site."""
        t = self.state.time
        for body in self._bodies():
            if body.kind == "star":
                self._draw_star(body, cam)
                continue
            sb = next(b for b in self._surface_bodies() if b["body"] is body)
            self._draw_surface_body(sb, cam)
            center = self._to_screen(*body.position(t), cam)
            r_px = max(3.0, body.radius * cam[2])
            soi_px = body.soi * cam[2]
            if 1.4 * r_px < soi_px < 2500 and self._on_screen(center, margin=soi_px):
                self.pg.draw.circle(self.surf, SPACE_LINE, center, soi_px, width=1)

    # --- rocket -----------------------------------------------------------------

    def _frame_fn(
        self, world_pos: Pt, theta: float, size: float, cam: Cam
    ) -> Callable[[float, float], Pt]:
        """Maps rocket-frame coords (+x = nose, units of `size`) to screen."""
        pos = self._to_screen(*world_pos, cam)
        c, s = math.cos(theta + self._rot), math.sin(theta + self._rot)

        def at(fx: float, fy: float) -> Pt:
            fx, fy = fx * size, fy * size
            return (pos[0] + fx * c - fy * s, pos[1] - (fx * s + fy * c))

        return at

    def _vacuum(self) -> float:
        """0 at sea level .. 1 with no air at all, around the body the rocket is bound to."""
        fs, sim = self.state, self.sim
        if fs.soi != "planet":
            return 1.0
        return 1.0 - min(1.0, sim.planet.density(fs.altitude) / sim.planet.rho0)

    def _legs_out(self) -> bool:
        """v1 touchdown rules: legs come down within 300 m of the surface or on contact."""
        fs = self.state
        if self.sim.touchdown is None:
            return False
        _, cx, cy, _, radius, _ = self._soi()
        return fs.contact or math.hypot(fs.x - cx, fs.y - cy) - radius < 300.0

    def _draw_rocket(self, cam: Cam) -> None:
        pg = self.pg
        fs = self.state
        art = self._art
        base = art.stages[fs.stage].x0  # the stack's origin is the base of the current stage
        # true scale up close; far away a minimum pixel length plus the ship marker
        ppm = max(cam[2], MIN_ROCKET_PX / art.length_from(0))

        d = fs.debris
        if d is not None and fs.stage > 0:
            dx, dy, dtheta = d
            if self._on_screen(self._to_screen(dx, dy, cam), margin=100):
                dat = self._frame_fn((dx, dy), dtheta, ppm, cam)
                x0 = art.stages[fs.stage - 1].x0
                draw_stage(pg, self.surf, lambda fx, fy: dat(fx - x0, fy), art, fs.stage - 1)

        self._draw_glow(cam, ppm, art.length_from(fs.stage))
        at0 = self._frame_fn((fs.x, fs.y), fs.theta, ppm, cam)

        def at(fx: float, fy: float) -> Pt:
            return at0(fx - base, fy)

        legs = fs.stage == len(art.stages) - 1 and self._legs_out()
        for i in range(fs.stage, len(art.stages)):
            draw_stage(pg, self.surf, at, art, i, legs)
        if self.blend > 0.5 or ppm > 1.5 * cam[2]:  # ship marker: easy to spot at planet scale
            pg.draw.circle(self.surf, ACCENT, self._to_screen(fs.x, fs.y, cam), 10, width=1)

        td = self.sim.touchdown
        if td is not None and fs.hold > 0.0:  # the touchdown hold: a ring that fills in
            r = max(14.0, 0.7 * art.length_from(fs.stage) * ppm)
            c = self._to_screen(fs.x, fs.y, cam)
            rect = self.pg.Rect(c[0] - r, c[1] - r, 2 * r, 2 * r)
            frac = min(1.0, fs.hold / td.hold_seconds)
            self.pg.draw.circle(self.surf, BAR_BG, c, r, width=2)
            if frac > 0.0:
                self.pg.draw.arc(
                    self.surf, GOOD, rect, math.pi / 2, math.pi / 2 + 2 * math.pi * frac, 3
                )

        throttle = fs.throttle
        if throttle > 0.0 and fs.termination is None:
            flick = 1.0 + 0.22 * (np.random.random() - 0.5)
            L, hw = plume(art, fs.stage, throttle, self._vacuum())
            L *= flick
            pg.draw.polygon(
                self.surf, FLAME_OUT, [at(base + 0.02, hw), at(base + 0.02, -hw), at(base - L, 0.0)]
            )
            pg.draw.polygon(
                self.surf,
                FLAME_IN,
                [at(base + 0.02, 0.6 * hw), at(base + 0.02, -0.6 * hw), at(base - 0.55 * L, 0.0)],
            )

    def _track_phase(self) -> None:
        """Per frame: note a mission phase change (the trail before it is
        dimmed) and ease the reentry glow."""
        fs, info = self.state, self.info
        if len(self.trail) < (self._cut or 0) or fs.step == 0:
            self._cut = None
        phase = (info.get("returning"), fs.soi)
        if self._phase is not None and phase != self._phase:
            self._cut = len(self.trail)
        self._phase = phase
        p = self.sim.planet
        speed = math.hypot(fs.vx, fs.vy)
        q = 0.5 * p.density(max(0.0, fs.altitude)) * speed**2  # dynamic pressure, Pa
        vr = (fs.x * fs.vx + fs.y * fs.vy) / (math.hypot(fs.x, fs.y) or 1.0)
        ref = 8e6 * (math.sqrt(p.mu / p.radius) / 2426.0) ** 3
        want = 0.0
        if vr < 0 and fs.soi == "planet":
            want = max(0.0, min(1.0, (q * speed / ref - 0.2) * 1.25))
        self._glow += (want - self._glow) * 0.15

    def _draw_glow(self, cam: Cam, ppm: float, length: float) -> None:
        """Reentry glow: a hot halo on the vehicle and a streak along the path it came by."""
        fs = self.state
        g = self._glow
        if g < 0.02:
            return
        sx, sy = self._to_screen(fs.x, fs.y, cam)
        bx, by = self._to_screen(fs.x - fs.vx, fs.y - fs.vy, cam)  # one second back
        n = math.hypot(bx - sx, by - sy) or 1.0
        ux, uy = (bx - sx) / n, (by - sy) / n
        r = max(14.0, length * ppm) * (1.2 + 1.8 * g)
        fx = self._fx
        fx.fill((0, 0, 0, 0))
        steps = 24
        for k in range(steps, -1, -1):  # tail first, so the head overdraws it
            t = k / steps
            c = (sx + ux * r * 2.6 * t, sy + uy * r * 2.6 * t)
            alpha = round(255 * 0.55 * g * (1 - t) ** 1.5)
            self.pg.draw.circle(
                fx, (255, 100 + round(50 * (1 - t)), 40, alpha), c, max(3.0, r * (0.8 - 0.5 * t))
            )
        for j in range(12):  # the head: rings from a faint rim to a hot core
            f = j / 11
            col = (255, round(110 + 104 * f), round(50 + 90 * f), round(255 * g * (0.1 + 0.6 * f)))
            self.pg.draw.circle(fx, col, (sx, sy), r * (0.9 - 0.7 * f))
        self.surf.blit(fx, (0, 0))

    # --- wayfinding -------------------------------------------------------------

    def _target(self) -> tuple[float, float, str] | None:
        """(x, y, label) of what the mission wants the rocket to reach now:
        the target body and then its landing site, or the pad on the way home."""
        fs, sim = self.state, self.sim
        if fs.termination is not None:
            return None
        # the site mission's target is the one non-star body the sim carries
        tb = next((b for b in self._bodies() if b.kind != "star"), None)
        if tb is not None and fs.site_angle is not None:
            if fs.soi == tb.name:
                return (*tb.site_world(fs.time, fs.site_angle), "site")
            return (*tb.position(fs.time), tb.name)
        if self.info.get("returning") and fs.soi == "planet":
            return 0.0, sim.planet.radius, "pad"
        return None

    def _impact_point(self) -> tuple[float, float, float] | None:
        """(x, y, miss m): where the coasting conic meets the surface of the
        body the rocket is bound to, and how far that is from the site or pad."""
        fs = self.state
        _soi, cx, cy, mu, R, body = self._soi()
        if fs.termination is not None or (body is not None and body.kind == "star"):
            return None
        vr = ((fs.x - cx) * (fs.vx) + (fs.y - cy) * fs.vy) / (math.hypot(fs.x - cx, fs.y - cy) or 1)
        alt = math.hypot(fs.x - cx, fs.y - cy) - R
        if alt < 50.0 or not (self.info.get("returning") or vr < 0):
            return None
        if body is None:
            hit, miss = impact_point(mu, R, fs.x, fs.y, fs.vx, fs.vy, math.pi / 2)
            if not hit:
                return None
            a = math.pi / 2 + miss
            return R * math.cos(a), R * math.sin(a), R * abs(miss)
        site = fs.site_angle or 0.0
        g = Guidance(body, fs.time, fs.x, fs.y, fs.vx, fs.vy, site, 0.0, 0.0)
        if not (g.impact.reaches and math.isfinite(g.impact.dt)):
            return None
        miss = g.actual_miss
        a = body.angle(fs.time) + site + miss / R
        return cx + R * math.cos(a), cy + R * math.sin(a), abs(miss)

    def _draw_wayfinding(self, cam: Cam) -> None:
        """The target arrow (a ring on it when visible) and the predicted
        touchdown marker, coloured by miss distance. T toggles both."""
        self.target_screen = self.impact_screen = None
        if not self.overlays:
            return
        fs, pg = self.state, self.pg
        hit = self._impact_point()
        if hit is not None:
            x, y = self._to_screen(hit[0], hit[1], cam)
            self.impact_screen = (x, y, hit[2])
            if self._on_screen((x, y), margin=-20):
                col = GOOD if hit[2] <= 500 else WARM if hit[2] <= 5000 else BAD
                pg.draw.line(self.surf, col, (x - 7, y - 7), (x + 7, y + 7), 2)
                pg.draw.line(self.surf, col, (x - 7, y + 7), (x + 7, y - 7), 2)
                self._label(f"impact {_km(hit[2])}", col, x + 10, y - 22)
        target = self._target()
        if target is None:
            return
        x, y = self._to_screen(target[0], target[1], cam)
        text = f"{target[2]} {_km(math.hypot(target[0] - fs.x, target[1] - fs.y))}"
        edge = self._edge_arrow(x, y, MOON_SITE, text, inset=26)
        self.target_screen = (x, y, edge is not None)
        if edge is None:
            pg.draw.circle(self.surf, MOON_SITE, (x, y), 14, width=2)
            self._label(text, MOON_SITE, x + 18, y - 8)

    # --- HUD --------------------------------------------------------------------

    def _panel(self, w: float, h: float, alpha: int = 150) -> pygame.Surface:
        p = self.pg.Surface((w, h), self.pg.SRCALPHA)
        p.fill((10, 13, 24, alpha))
        return p

    def _headline(self, body: CelestialBody | None) -> dict[str, float]:
        """The HUD's altitude, speed, vr and vt. Inside a secondary body's
        sphere of influence they are body-relative, matching the frame the
        info elements switched to; between bodies (ToMars) heliocentric,
        with the distance to the star in the altitude slot; otherwise the
        env's own planet-frame numbers."""
        fs = self.state
        if body is None:
            info = self.info
            return {
                "alt_km": info["altitude"] / 1000,
                "speed": info["speed"],
                "vr": info["vr"],
                "vt": info["vt"],
            }
        args = (fs.x, fs.y, fs.vx, fs.vy, fs.time)
        vr, vt = body.radial_tangential(*args)
        if body.kind == "star":
            alt = body.distance(fs.x, fs.y, fs.time)
        else:
            alt = body.altitude(fs.x, fs.y, fs.time)
        return {"alt_km": alt / 1000, "speed": body.relative_speed(*args), "vr": vr, "vt": vt}

    def _status(
        self, info: dict[str, Any], soi_name: str, body: CelestialBody | None
    ) -> tuple[str, str, Color]:
        """(phase, objective, color) for the HUD's top-centre panel, from the
        info the env already publishes."""
        returning = info.get("returning")
        if body is not None:
            phase = "INTERPLANETARY" if body.kind == "star" else f"{soi_name.upper()} SOI"
        elif info["orbit"]:
            phase = "ORBIT"
        elif info["in_space"]:
            phase = "IN SPACE"
        elif returning:
            phase = "DESCENT"
        elif info["altitude"] < 1.0 and info["speed"] < 1.0:
            phase = "ON THE PAD"
        else:
            phase = "ASCENT"
        site = info.get("moon_site_distance", info.get("mars_site_distance"))
        hold = f"Hold orbit {info['orbit_progress']:.0%}" if "orbit_progress" in info else None
        if site is not None:
            target = "the Moon" if "moon_site_distance" in info else "Mars"
            if body is not None and body.kind != "star":
                goal = f"Land on the site \u00b7 {_km(site)}"
            elif info["transfer"]:
                goal = f"Fly to {target}"
            else:
                goal = hold if info["orbit"] and hold else "Reach orbit"
        elif returning:
            where = f" \u00b7 {_km(info['pad_downrange'])}"
            goal = ("Return to the pad" if info["in_space"] else "Land on the pad") + where
        elif info["orbit"]:
            goal = hold or "Orbit reached"
        else:
            goal = "Reach orbit"
        return phase, goal, GOOD if phase == "ORBIT" else ACCENT

    def _draw_hud(self) -> None:
        pg = self.pg
        sim = self.sim
        fs = self.state
        info = self.info
        soi_name, _bx, _by, _mu, _r, body = self._soi()
        head = self._headline(body)

        # left: altitude and speed big, then the details that apply right now
        apo, peri = info["apoapsis"], info["periapsis"]
        rows = [(f"vr {_fmt(head['vr'], 0, True)}", f"vt {_fmt(head['vt'], 0, True)}")]
        if math.isfinite(apo) and apo >= 1000:  # no Ap/Pe on the ground or on an escape path
            rows.append((f"Ap {_km(apo)}", f"Pe {_km(peri)}" if peri >= 0 else ""))
        rows += [
            (f"dv {_fmt(info['dv_remaining'])}", f"t {_fmt(info['time'])} s"),
            (
                f"stage {info['stage'] + 1}/{len(sim.rocket.stages)}",
                f"R {_fmt(info['episode_return'], 1)}",
            ),
        ]
        self.surf.blit(self._panel(280, 104 + 24 * len(rows)), (10, 10))
        self.surf.blit(self.font_huge.render(f"{_fmt(head['alt_km'], 1)} km", True, TEXT), (24, 18))
        self.surf.blit(self.font_huge.render(f"{_fmt(head['speed'])} m/s", True, TEXT), (24, 56))
        y = 100
        for left, right in rows:
            self.surf.blit(self.font.render(left, True, TEXT_DIM), (24, y))
            self.surf.blit(self.font.render(right, True, TEXT_DIM), (150, y))
            y += 24

        # right: fuel per stage and the throttle, labelled
        n = len(sim.rocket.stages)
        self.surf.blit(self._panel(190, 20 + 24 * (n + 1)), (W - 200, 10))
        y = 20
        for i, st in enumerate(sim.rocket.stages):
            frac = fs.fuel / st.prop_mass if i == fs.stage else (0.0 if i < fs.stage else 1.0)
            color = TEXT if i == fs.stage else TEXT_DIM
            self.surf.blit(self.font_small.render(f"Stage {i + 1}", True, color), (W - 192, y))
            pg.draw.rect(self.surf, BAR_BG, (W - 120, y + 1, 100, 13), border_radius=3)
            if frac > 0:
                pg.draw.rect(self.surf, FUEL, (W - 120, y + 1, 100 * frac, 13), border_radius=3)
            y += 24
        self.surf.blit(self.font_small.render("Throttle", True, TEXT), (W - 192, y))
        pg.draw.rect(self.surf, BAR_BG, (W - 120, y + 1, 100, 13), border_radius=3)
        thr = fs.throttle
        if thr > 0:
            pg.draw.rect(self.surf, THROTTLE, (W - 120, y + 1, 100 * thr, 13), border_radius=3)

        # top centre: mission phase and the current objective
        if fs.termination is None:
            phase, goal, color = self._status(info, soi_name, body)
            ph = self.font_small.render(phase, True, color)
            ob = self.font_obj.render(goal, True, TEXT)
            bw = max(ph.get_width(), ob.get_width()) + 32
            self.surf.blit(self._panel(bw, 56, alpha=170), (W / 2 - bw / 2, 10))
            self.surf.blit(ph, (W / 2 - ph.get_width() / 2, 16))
            self.surf.blit(ob, (W / 2 - ob.get_width() / 2, 36))

        if fs.termination is not None:
            msgs = {
                "crashed": ("CRASHED", BAD),
                "landed": ("LANDED", TEXT),
                "landed_on_pad": ("LANDED ON THE PAD", GOOD),
                "landed_moon": ("LANDED ON THE MOON", GOOD),
                "landed_moon_site": ("LANDED ON THE SITE", GOOD),
                "landed_mars": ("LANDED ON MARS", GOOD),
                "landed_mars_site": ("LANDED ON THE SITE", GOOD),
                "escaped": ("ESCAPED THE PLANET", ORBIT_PATH),
                "orbit": ("STABLE ORBIT", GOOD),
                "time_limit": ("TIME'S UP", TEXT),
            }
            text, color = msgs.get(fs.termination, (fs.termination.upper(), TEXT))
            banner = self.font_big.render(text, True, color)
            sub_text = f"return {_fmt(info['episode_return'], 1)}"
            if info.get("returning") and fs.termination in ("landed", "landed_on_pad", "crashed"):
                sub_text += f"   {_km(info['pad_downrange'])} from pad"
            sub = self.font.render(sub_text, True, TEXT_DIM)
            bw = max(banner.get_width(), sub.get_width()) + 48
            panel = self._panel(bw, 74, alpha=190)
            self.surf.blit(panel, (W / 2 - bw / 2, 12))
            self.surf.blit(banner, (W / 2 - banner.get_width() / 2, 24))
            self.surf.blit(sub, (W / 2 - sub.get_width() / 2, 58))

    # --- frame ------------------------------------------------------------------

    def draw(
        self, state: FlightState, info: dict[str, Any], trail: list[Pt]
    ) -> np.ndarray[Any, Any] | None:
        pg = self.pg
        self.state, self.info, self.trail = state, info, trail
        if self.mode == "human":
            for event in pg.event.get(
                eventtype=[pg.MOUSEWHEEL, pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP, pg.MOUSEMOTION]
            ):
                self.handle_event(event)
            for event in pg.event.get(eventtype=pg.KEYDOWN):
                if not self.handle_event(event):
                    pg.event.post(event)  # not a camera key: the script's to read
        self._track_phase()
        cam = self._camera()
        self._taken = [
            self.pg.Rect(0, 0, 300, 280),  # left readout panel
            self.pg.Rect(W - 200, 0, 200, 140),  # fuel and throttle bars
            self.pg.Rect(300, 0, W - 500, 66),  # phase and objective
        ]

        self.surf.fill(SPACE)
        for x, y, r in self.stars:
            pg.draw.circle(self.surf, STAR, (x, y), r)
        self._draw_surface_body(self._surface_bodies()[0], cam)
        self._draw_space_line(cam)
        self._draw_orbit(cam)
        self._draw_secondary_bodies(cam)
        self._draw_trail(cam)
        self._draw_rocket(cam)
        self._draw_wayfinding(cam)
        self._draw_hud()
        self._draw_marker(cam)

        if self.mode == "human":
            self._draw_controls()
            assert self.window is not None and self.clock is not None  # human mode opened both
            self.window.blit(self.surf, (0, 0))
            pg.event.pump()
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        frame = pg.surfarray.array3d(self.surf)
        image: np.ndarray[Any, Any] = np.transpose(frame, (1, 0, 2))
        return image

    def close(self) -> None:
        if self.window is not None:
            self.pg.display.quit()
            self.pg.quit()
