/** The missions the app offers: card text, difficulty, and which modes and assets each has. */

export interface MissionInfo {
  id: string;
  title: string;
  difficulty: 1 | 2 | 3 | 4;
  goal: string;
  blurb: string;
  /** Practice landings start in orbit around the target and take a start bank. */
  practice?: { bank: string; policy?: string };
  /** Seconds-per-real-second defaults for the watch modes. */
  watchWarp: number;
  practiceOf?: string;
}

export const MISSIONS: MissionInfo[] = [
  { id: "orbital_gym/TwoStageToOrbit-v0", title: "To Orbit", difficulty: 1, goal: "Reach a stable orbit.", blurb: "Two stages, one planet. Climb, turn, and circularise.", watchWarp: 1 },
  { id: "orbital_gym/OrbitAndReturn-v0", title: "Orbit and Return", difficulty: 2, goal: "Orbit once, come back, land on the pad.", blurb: "Everything above, then a powered landing at the launch site.", watchWarp: 1 },
  { id: "orbital_gym/ToMoon-v1", title: "To the Moon", difficulty: 3, goal: "Fly to the Moon and land on legs at the site.", blurb: "Transfer, capture and a precision landing under the touchdown rules.", watchWarp: 2 },
  { id: "orbital_gym/ToMars-v0", title: "To Mars", difficulty: 4, goal: "Cross the star system and land on Mars.", blurb: "A three-stage stack, an interplanetary transfer and a landing through thin air.", watchWarp: 2 },
  { id: "orbital_gym/MoonLandingFromOrbit-v1", title: "Moon landing", difficulty: 2, goal: "Land on the site, starting in lunar orbit.", blurb: "Just the hard part, with legs. A trained AI can show you how.", practice: { bank: "moon_v1", policy: "policy_moon_v1" }, watchWarp: 1 },
  { id: "orbital_gym/MoonLandingFromOrbit-v0", title: "Moon landing (no legs)", difficulty: 2, goal: "Land softly on the site, starting in lunar orbit.", blurb: "The forgiving version: touch down below the crash speed.", practice: { bank: "moon_v0", policy: "policy_moon_v0" }, watchWarp: 1 },
  { id: "orbital_gym/MarsLandingFromOrbit-v0", title: "Mars landing", difficulty: 3, goal: "Land on Mars, starting in orbit.", blurb: "Thin air helps a little. Mind the fuel.", practice: { bank: "mars_v0" }, watchWarp: 1 },
];

export const byId = (id: string): MissionInfo | undefined => MISSIONS.find((m) => m.id === id);
export const DIFFICULTY = ["", "Easy", "Medium", "Hard", "Very hard"];
