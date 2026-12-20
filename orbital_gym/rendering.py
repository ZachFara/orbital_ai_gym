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
from typing import Any, ClassVar

import numpy as np

from .simulation import Simulation
from .vehicle_art import build_vehicle, draw_stage, plume

W, H = 960, 720
MIN_ROCKET_PX = 22.0  # the stack is never drawn shorter than this; the ship marker rings it
ZOOM_STEP = 1.25  # per key press, wheel notch or button click (manual camera)
SPAN_MIN = 100.0  # manual view half-width floor, m (a 200 m wide view)
LADDER_BASE, LADDER_RATIO = 120.0, 2.0  # auto zoom levels (view half-width, m)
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
MOON = (190, 196, 208)
MOON_SHADE = (142, 150, 166)
MOON_SITE = (255, 214, 110)
MARS = (206, 122, 86)
MARS_SHADE = (150, 84, 60)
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


def _lerp(a, b, t):
    return a + (b - a) * t


def _mix(c1, c2, t):
    return tuple(round(_lerp(c1[i], c2[i], t)) for i in range(3))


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
    def __init__(self, sim: Simulation, mode: str, fps: int = 30):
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
        self.info: dict = {}
        self.trail: list = []
        pygame.font.init()
        self.font_huge = pygame.font.Font(None, 52)  # altitude and speed
        self.font_big = pygame.font.Font(None, 34)
        self.font_obj = pygame.font.Font(None, 30)  # the objective line
        self.font = pygame.font.Font(None, 24)  # detail rows
        self.font_small = pygame.font.Font(None, 20)  # map labels, bar labels
        self.surf = pygame.Surface((W, H))
        self.window = None
        self.clock = None
        if mode == "human":
            pygame.init()
            pygame.display.set_caption("TwoStageToOrbit")
            self.window = pygame.display.set_mode((W, H))
            self.clock = pygame.time.Clock()

        rng = random.Random(7)
        self.stars = [
            (rng.uniform(0, W), rng.uniform(0, H), rng.choice((1, 1, 1, 2))) for _ in range(130)
        ]
        # surface features near the pad: (arc offset m, half-width m, height m)
        self.hills = [
            (o, rng.uniform(250.0, 900.0), rng.uniform(40.0, 150.0))
            for o in (rng.uniform(-30000.0, 30000.0) for _ in range(34))
        ]
        self._art = build_vehicle(sim.rocket)
        self._span = None  # smoothed view half-width, m
        self.blend = 0.0  # smoothed rocket-view -> map-view factor
        self._fblend = 0.0  # smoothed planet-focus -> moon-focus factor
        self._level: int | None = None  # current auto zoom level (ladder index)
        self.auto = True  # automatic camera; any manual zoom or pan turns it off
        self._gliding = False  # F pressed: easing back to the auto framing
        self._drag = False
        self._auto_cam = self._view = (0.0, 0.0, LADDER_BASE)  # cx, cy, half-width m
        self.marker: tuple[float, float] | None = None  # off-screen rocket arrow, if drawn
        self._taken: list = []  # screen rects of this frame's labels and HUD panels

    # --- camera ---------------------------------------------------------------

    def _bodies(self):
        """The env's secondary `CelestialBody` objects (none for the pure
        launch-planet missions)."""
        return list(self.sim.bodies)

    def _soi(self):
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

    def _auto_camera(self):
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
        span_rocket = max(LADDER_BASE, 90.0 + 1.2 * alt_view)  # pad and touchdown: ~240 m wide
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
        bias = 0.18 * self._span * (1.0 - m)
        cx = _lerp(fs.x + upx / un * bias, fx, m)
        cy = _lerp(fs.y + upy / un * bias, fy, m)
        return cx, cy, self._span

    def _ladder(self, want: float) -> float:
        """The zoom level (half-width m) covering `want`: it widens as soon as
        `want` outgrows the current level, and narrows only once `want` has
        fallen well inside the next level down."""
        k = max(0, math.ceil(math.log(want / LADDER_BASE, LADDER_RATIO) - 1e-9))
        cur = self._level
        if cur is None or k > cur or want < LADDER_BASE * LADDER_RATIO ** (cur - 1) * 0.9:
            self._level = cur = k
        return LADDER_BASE * LADDER_RATIO**cur

    def _camera(self):
        """(centre x, centre y, pixels per metre). Auto follows `_auto_camera`
        (which keeps updating under manual control, so F has somewhere to
        glide to). Manual -- human mode only -- shows the user's own centre and
        span; `F` eases it back to the automatic framing."""
        acx, acy, aspan = self._auto_camera()
        self._auto_cam = (acx, acy, aspan)
        if self.mode != "human" or self.auto:
            self._view = (acx, acy, aspan)
        elif self._gliding:
            cx, cy, span = self._view
            cx, cy = _lerp(cx, acx, GLIDE), _lerp(cy, acy, GLIDE)
            span = span * math.exp(GLIDE * math.log(aspan / span))
            self._view = (cx, cy, span)
            if math.hypot(cx - acx, cy - acy) < 0.02 * aspan and abs(math.log(span / aspan)) < 0.02:
                self.auto, self._gliding = True, False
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

    def _zoom_at(self, factor: float, pos) -> None:
        """Zoom in by `factor` keeping the world point under `pos` fixed."""
        self._go_manual()
        cx, cy, span = self._view
        ppm = (W / 2) / span
        wx, wy = cx + (pos[0] - W / 2) / ppm, cy - (pos[1] - H / 2) / ppm
        span = max(SPAN_MIN, min(self._span_max(), span / factor))
        ppm = (W / 2) / span
        self._view = (wx - (pos[0] - W / 2) / ppm, wy + (pos[1] - H / 2) / ppm, span)

    def focus_rocket(self) -> None:
        """Glide back to the rocket and turn Auto back on."""
        if not self.auto:
            self._gliding = True

    def _buttons(self):
        """The on-screen buttons: (label, rect, action); action is a zoom
        factor, or None for "focus rocket"."""
        pg = self.pg
        x, y, s = W - 44, H - 118, 30
        return [
            ("+", pg.Rect(x, y, s, s), ZOOM_STEP),
            ("-", pg.Rect(x, y + s + 6, s, s), 1.0 / ZOOM_STEP),
            ("F  focus rocket", pg.Rect(W - 150, y + 2 * (s + 6), 136, s), None),
        ]

    def handle_event(self, event) -> bool:
        """Camera input from a pygame event: + / = / keypad + and - / keypad -
        zoom (about the screen centre), the mouse wheel zooms about the cursor,
        a left-drag pans, F or the "focus rocket" button glides back to the
        rocket. Any zoom or pan switches Auto off. Returns whether the event
        was consumed. In human mode `draw()` reads the mouse events and the
        zoom/focus keys itself, so every entry point gets them; scripts that
        drain the queue (fly_manual) may forward every event here too."""
        pg = self.pg
        if event.type == pg.KEYDOWN:
            if event.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                self._zoom_at(ZOOM_STEP, (W / 2, H / 2))
            elif event.key in (pg.K_MINUS, pg.K_KP_MINUS):
                self._zoom_at(1.0 / ZOOM_STEP, (W / 2, H / 2))
            elif event.key == pg.K_f:
                self.focus_rocket()
            else:
                return False
            return True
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
            cx, cy, span = self._view
            ppm = (W / 2) / span
            self._view = (cx - event.rel[0] / ppm, cy + event.rel[1] / ppm, span)
            return True
        return False

    def _draw_controls(self):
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

    def _draw_marker(self, cam):
        """An arrow at the screen edge pointing at the rocket when it is out of view."""
        self.marker = None
        fs = self.state
        x, y = self._to_screen(fs.x, fs.y, cam)
        if 0 <= x <= W and 0 <= y <= H:
            return
        dx, dy = x - W / 2, y - H / 2
        t = min((W / 2 - 24) / max(abs(dx), 1e-9), (H / 2 - 24) / max(abs(dy), 1e-9))
        px, py = W / 2 + dx * t, H / 2 + dy * t
        self.marker = (px, py)
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        tip = (px + ux * 12, py + uy * 12)
        a = (px - ux * 8 - uy * 8, py - uy * 8 + ux * 8)
        b = (px - ux * 8 + uy * 8, py - uy * 8 - ux * 8)
        self.pg.draw.polygon(self.surf, ACCENT, [tip, a, b])
        away = _km(math.hypot(fs.x - cam[0], fs.y - cam[1]))
        img = self.font_small.render(f"rocket {away}", True, ACCENT)
        self.surf.blit(
            img, (px - ux * 20 - img.get_width() / 2, py - uy * 20 - img.get_height() / 2)
        )

    def _to_screen(self, x, y, cam):
        cx, cy, ppm = cam
        return ((x - cx) * ppm + W / 2, -(y - cy) * ppm + H / 2)

    def _on_screen(self, pt, margin=2000.0):
        return -margin <= pt[0] <= W + margin and -margin <= pt[1] <= H + margin

    def _draw_runs(self, pts, color, cam):
        """Polyline of world points, split into on-screen runs (no clamping)."""
        run = []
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

    def _surface_angles(self, cam, radius, extra=0.002, origin=(0.0, 0.0)):
        cx, cy, ppm = cam
        cx, cy = cx - origin[0], cy - origin[1]
        if math.hypot(cx, cy) < 1.0:
            ang0 = math.atan2(self.state.y - origin[1], self.state.x - origin[0])
        else:
            ang0 = math.atan2(cy, cx)
        half = 1.5 * (W / ppm) / radius + extra
        return ang0, min(math.pi, half)

    def _fill_below(self, radius, color, cam, edge=None, origin=(0.0, 0.0)):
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
        inner = max(0.05 * radius, radius - 8.0 * (W / ppm))
        lo = [
            self._to_screen(ox + inner * math.cos(a), oy + inner * math.sin(a), cam)
            for a in (ang0 + half, ang0 - half)
        ]
        lo = [(max(-30000.0, min(30000.0, x)), max(-30000.0, min(30000.0, y))) for x, y in lo]
        pg.draw.polygon(self.surf, color, pts + lo)
        if edge:
            pg.draw.aalines(self.surf, edge, False, pts)

    def _draw_atmosphere(self, cam):
        p = self.sim.planet
        top = 1.25 * p.space_altitude
        n = 20
        for i in reversed(range(n)):
            alt = top * ((i + 1) / n) ** 1.35
            color = _mix(SKY, SPACE, (alt / top) ** 0.65)
            self._fill_below(p.radius + alt, color, cam)

    def _label(self, text, color, x, y):
        """Blit a map label at (x, y), nudged clear of the labels and HUD
        panels already drawn this frame, or skipped when there is no room."""
        img = self.font_small.render(text, True, color)
        rect = _free_spot(img.get_rect(topleft=(round(x), round(y))), self._taken)
        if rect is not None:
            self.surf.blit(img, rect)
            self._taken.append(rect.inflate(4, 2))

    def _draw_space_line(self, cam):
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

    def _draw_surface_features(self, cam):
        pg = self.pg
        p = self.sim.planet
        ppm = cam[2]
        R = p.radius
        if ppm < 0.012:  # features would be sub-pixel noise; mark the pad instead
            s = self._to_screen(0.0, R, cam)
            if self._on_screen(s, margin=0):
                pg.draw.circle(self.surf, PAD, s, 3)
                self._label("pad", TEXT_DIM, s[0] + 6, s[1] - 6)
            return

        def at(arc_m, up_m):
            a = math.pi / 2 + arc_m / R  # pad is at angle pi/2
            r = R + up_m
            return self._to_screen(r * math.cos(a), r * math.sin(a), cam)

        for off, hw, hh in self.hills:
            tri = [at(off - hw, 0.0), at(off, hh), at(off + hw, 0.0)]
            if any(self._on_screen(t, margin=200) for t in tri):
                pg.draw.polygon(self.surf, GROUND_DARK, tri)
        # launch pad: a slab the rocket stands on, plus a small tower
        deck = [at(-70, 4), at(70, 4), at(70, -24), at(-70, -24)]
        if any(self._on_screen(t, margin=200) for t in deck):
            pg.draw.polygon(self.surf, PAD, deck)
            pg.draw.polygon(self.surf, PAD_DARK, [at(-58, 64), at(-46, 64), at(-46, 4), at(-58, 4)])

    # --- trajectory -------------------------------------------------------------

    def _orbit_path(self):
        """Trajectory conic in the frame of the SOI body, KSP-style: near
        the moon it is moon-relative and drawn around the moon. Bound,
        reasonably-round orbits draw as the full ellipse; hyperbolic and
        near-parabolic paths draw as the arc ahead of the rocket -- an
        arriving lander is hyperbolic relative to the moon right up to the
        capture burn, and it should still see where it is headed."""
        sim = self.sim
        fs = self.state
        _soi_name, bx, by, mu, body_r, body = self._soi()
        rx, ry = fs.x - bx, fs.y - by
        if body is not None and body.kind != "star":
            mvx, mvy = body.velocity(fs.time)
            vx, vy = fs.vx - mvx, fs.vy - mvy
            min_apo = 0.05 * body_r  # any bound orbit about the body is interesting
            r_lim = body.soi
        elif body is not None:
            svx, svy = body.velocity(fs.time)
            vx, vy = fs.vx - svx, fs.vy - svy
            min_apo = 0.05 * body_r
            r_lim = 3.0 * self._system_span()
        else:
            vx, vy = fs.vx, fs.vy
            min_apo = 0.3 * sim.planet.space_altitude
            r_lim = 3.2 * sim.planet.radius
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

    def _draw_orbit(self, cam):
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

    def _draw_trail(self, cam):
        trail = self.trail
        pts = trail[:: max(1, len(trail) // 1200)] + trail[-1:]
        n = len(pts)
        if n < 2:
            return
        prev = None
        for i, (x, y) in enumerate(pts):
            s = self._to_screen(x, y, cam)
            ok = self._on_screen(s)
            if prev is not None and ok:
                color = _mix((70, 100, 128), TRAIL, 0.3 + 0.7 * (i / n))
                self.pg.draw.aaline(self.surf, color, prev, s)
            prev = s if ok else None

    BODY_COLORS: ClassVar[dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
        "moon": (MOON, MOON_SHADE),
        "planet": (MARS, MARS_SHADE),
    }

    def _draw_star(self, body, cam):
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

    def _draw_secondary_bodies(self, cam):
        """Every `CelestialBody` the env has: stars with their system orbits,
        moons and planets with their sphere of influence and landing site."""
        fs = self.state
        t = fs.time
        site_angle = fs.site_angle
        for body in self._bodies():
            if body.kind == "star":
                self._draw_star(body, cam)
                continue
            fill, shade = self.BODY_COLORS.get(body.kind, (MOON, MOON_SHADE))
            center = self._to_screen(*body.position(t), cam)
            r_px = max(3.0, body.radius * cam[2])
            if not self._on_screen(center, margin=200 + r_px):
                continue
            if r_px == 3.0:
                self.pg.draw.circle(self.surf, fill, center, r_px)
            else:  # a close-up of the surface: the disc is bigger than the screen
                self._fill_below(body.radius, fill, cam, edge=shade, origin=body.position(t))
            soi_px = body.soi * cam[2]
            if 1.4 * r_px < soi_px < 2500:
                self.pg.draw.circle(self.surf, SPACE_LINE, center, soi_px, width=1)
            if site_angle is None:
                continue
            site = self._to_screen(*body.site_world(t, site_angle), cam)
            if self._on_screen(site, margin=100):
                self.pg.draw.circle(self.surf, MOON_SITE, site, 4)
                self._label("site", MOON_SITE, site[0] + 6, site[1] - 6)

    # --- rocket -----------------------------------------------------------------

    def _frame_fn(self, world_pos, theta, size, cam):
        """Maps rocket-frame coords (+x = nose, units of `size`) to screen."""
        pos = self._to_screen(*world_pos, cam)
        c, s = math.cos(theta), math.sin(theta)

        def at(fx, fy):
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

    def _draw_rocket(self, cam):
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

        at0 = self._frame_fn((fs.x, fs.y), fs.theta, ppm, cam)

        def at(fx, fy):
            return at0(fx - base, fy)

        legs = fs.stage == len(art.stages) - 1 and self._legs_out()
        for i in range(fs.stage, len(art.stages)):
            draw_stage(pg, self.surf, at, art, i, legs)
        if self.blend > 0.5 or ppm > 1.5 * cam[2]:  # ship marker: easy to spot at planet scale
            pg.draw.circle(self.surf, ACCENT, self._to_screen(fs.x, fs.y, cam), 10, width=1)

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

    # --- HUD --------------------------------------------------------------------

    def _panel(self, w, h, alpha=150):
        p = self.pg.Surface((w, h), self.pg.SRCALPHA)
        p.fill((10, 13, 24, alpha))
        return p

    def _headline(self, body) -> dict[str, float]:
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

    def _status(self, info, soi_name, body):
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

    def _draw_hud(self):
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

    def draw(self, state, info, trail):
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
        cam = self._camera()
        self._taken = [
            self.pg.Rect(0, 0, 300, 280),  # left readout panel
            self.pg.Rect(W - 200, 0, 200, 140),  # fuel and throttle bars
            self.pg.Rect(300, 0, W - 500, 66),  # phase and objective
        ]

        self.surf.fill(SPACE)
        for x, y, r in self.stars:
            pg.draw.circle(self.surf, STAR, (x, y), r)
        self._draw_atmosphere(cam)
        self._fill_below(self.sim.planet.radius, GROUND, cam, edge=GROUND_EDGE)
        self._draw_surface_features(cam)
        self._draw_space_line(cam)
        self._draw_orbit(cam)
        self._draw_secondary_bodies(cam)
        self._draw_trail(cam)
        self._draw_rocket(cam)
        self._draw_hud()
        self._draw_marker(cam)

        if self.mode == "human":
            self._draw_controls()
            self.window.blit(self.surf, (0, 0))
            pg.event.pump()
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        frame = pg.surfarray.array3d(self.surf)
        return np.transpose(frame, (1, 0, 2))

    def close(self):
        if self.window is not None:
            self.pg.display.quit()
            self.pg.quit()
