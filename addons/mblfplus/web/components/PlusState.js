// The state of the page Non-negative latent classes: the choices of the settings card (`P.set`), the answers of the server (engine, defaults, check, result, samples) and the
// jobs.  Module level on purpose: a fit that was started keeps running, and the choices are kept, while the person looks at another page.
import { reactive } from 'vue';
import { useJob } from '/static/js/jobs.js';

export const BASE = '/api/addon/mblfplus';
export const TAB = 'addon:mblfplus:mblfplus';                 // the Help tab of the guide (manifest: help_tabs)

export const KINDS = [
  { value: 'mvtblf_plus', label: 'MvtBLF+ (free shape)', title: 'Every class is a non-negative surface of free shape over the EEM' },
  { value: 'bfp', label: 'BFP (Bayesian PARAFAC)', title: 'Every class is an emission spectrum times an excitation spectrum' },
];
export const NOISES = [
  { value: 'smooth_max', label: 'Floor, then proportional', title: 'The measurement error has a floor at low signal and grows in proportion to the signal above a knee; its three numbers are learned from the data' },
  { value: 'constant', label: 'Constant', title: 'The same measurement error at every signal level' },
];
export const LINKS = [
  { value: 'kasha', label: 'Linked to the absorbance', title: 'The excitation spectrum of every class is proportional to its absorbance spectrum (Kasha); the class then has an apparent quantum yield' },
  { value: 'free', label: 'Free', title: 'The excitation spectra are free; the absorbance of a class is a separate non-negative spectrum' },
];
export const PRESETS = [{ value: 'quick', label: 'Quick look' }, { value: 'standard', label: 'Standard' }, { value: 'thorough', label: 'Thorough' }];
export const PRESET_NOTES = {
  quick: 'to try the settings; the checks will often ask for more',
  standard: 'what the checks of the method expect',
  thorough: 'when the standard run does not pass its checks',
};

export function freshSettings() {
  return {
    kind: 'mvtblf_plus', K: 2, n_dark: 0, noise: 'smooth_max', link: 'kasha', slack: false,
    absorbance: true, covariates: [], preset: 'standard',
    custom: false, chains: 4, warmup: 1000, draws: 1000, adapt_delta: 0.9, max_treedepth: 10, keep: 400,
    priors: {}, grid: {}, basis: {}, absRange: false, abs_lo: null, abs_hi: null,
    seed: 1, title: '', allow_few: false,
  };
}

export const P = reactive({
  set: freshSettings(),
  primed: false,                                   // the advanced settings were filled from /defaults
  engine: null, engineError: '',
  defaults: null, defaultsError: '',
  check: { key: '', ans: null, error: '', busy: false },
  rid: null, res: null, resRid: null, resError: '', resBusy: false, fitError: '',
  tab: 'classes',
  view: { stat: 'median', cls: 0, sample: null, part: 'fitted' },
  samples: {},                                     // `${rid}|${sid}` -> {data, error, busy}
});

export const jobs = { fit: useJob(), engine: useJob() };

/** Fill the advanced settings from the defaults of the server (once, or again on request). */
export function prime(d, force = false) {
  if (!d || (P.primed && !force)) return;
  const s = P.set;
  for (const [k, v] of Object.entries(d.priors || {})) s.priors[k] = v.default;
  for (const [k, v] of Object.entries(d.grid || {})) s.grid[k] = v.default;
  for (const [k, v] of Object.entries(d.basis || {})) s.basis[k] = v.default;
  const r = d.request || {};
  if (!P.primed) {
    s.absorbance = !!(d.absorbance && d.absorbance.available) && (r.input ? r.input.absorbance !== false : true);
    const sa = r.sampler || {};
    if (r.sampler && sa.adapt_delta) s.adapt_delta = sa.adapt_delta;
  }
  P.primed = true;
}

/** The request of /check and /fit (the API of the add-on). */
export function requestBody(s = P.set) {
  const n = Number;
  const absorbance = !!s.absorbance;
  const model = { kind: s.kind, K: Math.round(n(s.K)), n_dark: absorbance ? Math.round(n(s.n_dark) || 0) : 0, noise: s.noise, priors: { ...s.priors } };
  if (s.kind === 'bfp') { model.link = absorbance ? s.link : 'free'; model.slack = !!s.slack; }
  const sampler = s.custom ? { chains: Math.round(n(s.chains)), warmup: Math.round(n(s.warmup)), draws: Math.round(n(s.draws)) } : { preset: s.preset };
  Object.assign(sampler, { adapt_delta: n(s.adapt_delta), max_treedepth: Math.round(n(s.max_treedepth)), keep: Math.round(n(s.keep)) });
  const input = { absorbance, covariates: s.covariates.slice(), grid: { ...s.grid }, basis: { ...s.basis },
    abs_range: absorbance && s.absRange && Number.isFinite(s.abs_lo) && Number.isFinite(s.abs_hi) ? [n(s.abs_lo), n(s.abs_hi)] : null };
  return { model, sampler, input, seed: Math.round(n(s.seed)), allow_few_samples: !!s.allow_few, title: String(s.title || '').trim() };
}

/** The settings of a fitted model (its `params`) back into the card. */
export function settingsFromParams(p) {
  const s = freshSettings(), mo = p.model || {}, sa = p.sampler || {}, inp = p.input || {};
  Object.assign(s, { kind: mo.kind || 'mvtblf_plus', K: mo.K ?? 2, n_dark: mo.n_dark ?? 0, noise: mo.noise || 'smooth_max', link: mo.link || 'kasha', slack: !!mo.slack,
    absorbance: !!inp.absorbance, covariates: (inp.covariates || []).slice(), priors: { ...(mo.priors || {}) }, grid: { ...(inp.grid || {}) }, basis: { ...(inp.basis || {}) },
    seed: p.seed ?? 1, title: p.title || '', allow_few: !!p.allow_few_samples });
  const presets = (P.defaults && P.defaults.presets) || {};
  const hit = Object.entries(presets).find(([, v]) => v.chains === sa.chains && v.warmup === sa.warmup && v.draws === sa.draws);
  if (hit) { s.preset = hit[0]; s.custom = false; } else s.custom = true;
  Object.assign(s, { chains: sa.chains ?? 4, warmup: sa.warmup ?? 1000, draws: sa.draws ?? 1000, adapt_delta: sa.adapt_delta ?? 0.9, max_treedepth: sa.max_treedepth ?? 10, keep: sa.keep ?? 400 });
  if (Array.isArray(inp.abs_range)) { s.absRange = true; [s.abs_lo, s.abs_hi] = inp.abs_range; }
  return s;
}

/** Problems of the settings the page can see itself (plain English; they block the fit). */
export function settingsIssues(s = P.set, d = P.defaults) {
  const out = [];
  const maxK = (d && d.max_K) || 8, maxDark = (d && d.max_dark) || 4;
  const whole = (x, lo, hi) => Number.isInteger(Number(x)) && Number(x) >= lo && Number(x) <= hi;
  if (!whole(s.K, 1, maxK)) out.push(`The number of classes must be a whole number from 1 to ${maxK}.`);
  if (s.absorbance && !whole(s.n_dark, 0, maxDark)) out.push(`The number of dark classes must be a whole number from 0 to ${maxDark}.`);
  if (s.custom && !(whole(s.chains, 1, 8) && whole(s.warmup, 50, 10000) && whole(s.draws, 50, 10000))) out.push('The chains (1 to 8), warm-up and kept iterations (50 to 10 000) must be whole numbers.');
  if (s.absorbance && s.absRange && !(Number(s.abs_lo) < Number(s.abs_hi))) out.push('The range of the absorbance must be two wavelengths, the lower first.');
  return out;
}
