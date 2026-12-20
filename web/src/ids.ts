/** Env ids follow Gymnasium's third-party convention: `orbital_gym/ToMoon-v1`. Links and file names use the short form. */
export const NAMESPACE = "orbital_gym/";
export const shortId = (id: string): string => (id.startsWith(NAMESPACE) ? id.slice(NAMESPACE.length) : id);
export const fullId = (id: string): string => (id.includes("/") ? id : NAMESPACE + id);
