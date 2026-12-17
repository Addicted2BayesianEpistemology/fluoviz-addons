// The state of the page Non-negative latent classes: the choices of steps 1 to 5 (`P.set`), the step shown, the answers of the server (engine, defaults, domain, check, preview,
// result, samples) and the jobs.  Module level on purpose: a fit that was started keeps running, and the choices are kept, while the person looks at another page.  When
// another project becomes the open one (`store.epoch`) everything is reset and the choices of that project are read back: they are remembered per project through
// PUT /api/state/ui (key `mblfplus`: the choices, the open model, the scan, the step).  `ctx` hands this state to FluoViz's stepper and step frame (FpcaStepper, FpcaFrame),
// as the Functional PCA page and the add-ons mblf, som and autoencoders do; the state itself stays this page's own.
import { reactive, watch } from 'vue';
import { useJob } from '/static/js/jobs.js';
import { store } from '/static/js/store.js';
import { put } from '/static/js/api.js';
import { debounce } from '/static/js/util.js';

export const BASE = '/api/addon/mblfplus';
export const TAB = 'addon:mblfplus:mblfplus';                 // the Help tab of the guide (manifest: help_tabs)

// ---------------------------------------------------------------- the steps (the Help guide and docs/ui.md quote these names: do not rename)
export const STEPS = [
  { n: 1, id: 'what', label: '1 · What to model' },
  { n: 2, id: 'domain', label: '2 · Domain' },
  { n: 3, id: 'basis', label: '3 · Basis' },
  { n: 4, id: 'model', label: '4 · Model and sampler' },
  { n: 5, id: 'fit', label: '5 · Fit' },
  { n: 6, id: 'results', label: '6 · Results' },
  { n: 7, id: 'predict', label: '7 · Prediction' },
  { n: 8, id: 'checks', label: '8 · Checks' },
  { n: 9, id: 'use', label: '9 · Use' },
];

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
    kind: 'mvtblf_plus', K: 2, n_dark: 0, noise: 'smooth_max', link: 'kasha', slack: false, deviation: false,
    absorbance: true, partial: false, covariates: [], categories: {}, eem_basis: 'gp', preset: 'standard',
    custom: false, chains: 4, warmup: 1000, draws: 1000, adapt_delta: 0.9, max_treedepth: 10, keep: 400,
    priors: {}, noise_priors: { fluorescence: {}, absorbance: {} }, bfp: {}, grid: {}, basis: {},
    points: { eem: 'auto', abs: 'auto', eem_share: 0.25, abs_share: 0.5 },     // 1.3.0: how the points are taken (steps = the spacings of `grid`, a request of an earlier version)
    absRange: false, abs_lo: null, abs_hi: null,
    emRange: false, em_lo: null, em_hi: null, exRange: false, ex_lo: null, ex_hi: null, min_coverage: 0.5,
    seed: 1, title: '', allow_few: false, loo: true,
  };
}

/** The choices of the scan card (POST /scan): the models, the numbers of classes, the seeds. */
export function freshScan() {
  return { kinds: ['mvtblf_plus'], K_min: 1, K_max: 3, stability: false, seeds: 3 };
}

export const P = reactive({
  set: freshSettings(),
  primed: false,                                   // the advanced settings were filled from /defaults
  engine: null, engineError: '',
  defaults: null, defaultsError: '',
  check: { key: '', ans: null, error: '', busy: false },
  restored: false,                                 // the choices were read back for this project
  rid: null, res: null, resRid: null, resError: '', resBusy: false, fitError: '', resStale: '',
  step: 1, visited: {},                            // the step shown (FluoViz's stepper reads `step` and `visited`)
  domain: { key: '', ans: null, error: '', busy: false },        // POST /domain
  preview: { key: '', ans: null, error: '', busy: false },       // POST /basis-preview
  tab: 'classes', tab7: 'one', tab8: 'convergence', pred: { sample: null, target: 'absorbance', stat: 'mean' },
  view: { stat: 'median', cls: 0, sample: null, part: 'fitted' },
  samples: {},                                     // `${rid}|${sid}` -> {data, error, busy}
  methods: {},                                     // rid -> {data, error, busy}
  scan: { set: freshScan(), rid: null, res: null, resRid: null, error: '', busy: false, stale: '', view: 'diff' },
});

export const jobs = { fit: useJob(), engine: useJob(), scan: useJob() };

/** Fill the advanced settings from the defaults of the server (once, or again on request; a setting remembered for the project is kept unless `force`). */
export function prime(d, force = false) {
  if (!d) return;
  const s = P.set;
  const fill = (to, from, f = (x) => x) => { for (const [k, v] of Object.entries(from || {})) if (force || to[k] === undefined) to[k] = f(v.default); };
  fill(s.priors, d.priors); fill(s.grid, d.grid); fill(s.basis, d.basis); fill(s.bfp, d.bfp);
  fill(s.basis, d.basis_choices); fill(s.basis, d.basis_counts);
  if (d.points && force) Object.assign(s.points, Object.fromEntries(Object.entries(d.points.defaults || {})));              // 1.2.0: the kernel, the length-scales and the number of functions (auto / null = from the data)
  for (const [m, keys] of Object.entries(d.noise_priors || {})) { if (!s.noise_priors[m]) s.noise_priors[m] = {}; fill(s.noise_priors[m], keys, short); }
  const r = d.request || {};
  if (!P.primed && !P.restored) {
    s.absorbance = !!(d.absorbance && d.absorbance.available) && (r.input ? r.input.absorbance !== false : true);
    const sa = r.sampler || {};
    if (r.sampler && sa.adapt_delta) s.adapt_delta = sa.adapt_delta;
  }
  P.primed = true;
}

/** A default of a noise prior as the field shows it (4 significant digits: the absorbance floor is 0.001 / sqrt(12)). */
const short = (v) => (typeof v === 'number' && Number.isFinite(v) ? Number(v.toPrecision(4)) : v);
/** Every value of a group of noise priors as the fields show it (a model's request or a remembered state carries the exact defaults). */
const shortAll = (g) => Object.fromEntries(Object.entries(g || {}).map(([k, v]) => [k, short(v)]));
/** The noise priors of the request: a value still equal to its shortened default is sent as the exact default (the same request, the same cache key). */
function noisePriors(s) {
  const out = {};
  for (const m of ['fluorescence', 'absorbance']) {
    const defs = (P.defaults && P.defaults.noise_priors && P.defaults.noise_priors[m]) || {};
    out[m] = {};
    for (const [k, v] of Object.entries(s.noise_priors[m] || {})) out[m][k] = defs[k] && typeof v === 'number' && v === short(defs[k].default) ? defs[k].default : v;
  }
  return out;
}

/** The basis of the request: a number of functions that is not a number is null (the truncation rule). */
function basisOf(b) {
  const out = { ...b };
  for (const k of ['n_basis', 'n_basis_abs']) out[k] = Number.isFinite(Number(out[k])) && out[k] !== null && out[k] !== '' ? Math.round(Number(out[k])) : null;
  return out;
}

/** The request of /check and /fit (the API of the add-on). */
export function requestBody(s = P.set) {
  const n = Number;
  const absorbance = !!s.absorbance;
  const model = { kind: s.kind, K: Math.round(n(s.K)), n_dark: absorbance ? Math.round(n(s.n_dark) || 0) : 0, noise: s.noise, priors: { ...s.priors } };
  if (s.noise === 'smooth_max') model.noise_priors = noisePriors(s);
  if (s.kind === 'bfp') {
    model.link = absorbance ? s.link : 'free'; model.slack = !!s.slack;
    model.deviation = !!s.deviation && absorbance && model.link === 'kasha';
    model.bfp = Object.fromEntries(Object.entries(s.bfp).map(([k, v]) => [k, v === '' || v === null || v === undefined ? null : n(v)]));
  }
  const sampler = s.custom ? { chains: Math.round(n(s.chains)), warmup: Math.round(n(s.warmup)), draws: Math.round(n(s.draws)) } : { preset: s.preset };
  Object.assign(sampler, { adapt_delta: n(s.adapt_delta), max_treedepth: Math.round(n(s.max_treedepth)), keep: Math.round(n(s.keep)) });
  // categories: {key: {coding: reference | sum, reference}} for the chosen covariates that are categories (PlusCategories.js); eem_basis: gp | tensor (PlusBasisChoice.js)
  const categories = Object.fromEntries(Object.entries(s.categories || {}).filter(([k]) => s.covariates.includes(k))
    .map(([k, v]) => [k, { coding: v.coding || 'reference', reference: v.coding === 'sum' ? null : (v.reference ?? null) }]));
  const pair = (on, lo, hi) => (on && Number.isFinite(lo) && Number.isFinite(hi) ? [n(lo), n(hi)] : null);
  const input = { absorbance, partial: absorbance && !!s.partial, covariates: s.covariates.slice(), categories, eem_basis: s.eem_basis || 'gp', points: { ...s.points }, ...(isLegacyPoints(s) ? { grid: { ...s.grid } } : {}), basis: basisOf(s.basis),
    abs_range: absorbance ? pair(s.absRange, s.abs_lo, s.abs_hi) : null, em_range: pair(s.emRange, s.em_lo, s.em_hi), ex_range: pair(s.exRange, s.ex_lo, s.ex_hi),
    min_coverage: Number.isFinite(Number(s.min_coverage)) ? n(s.min_coverage) : 0.5 };
  return { model, sampler, input, seed: Math.round(n(s.seed)), allow_few_samples: !!s.allow_few, loo: s.loo !== false, title: String(s.title || '').trim() };
}

/** The settings of a fitted model (its `params`) back into the card. */
export function settingsFromParams(p) {
  const s = freshSettings(), mo = p.model || {}, sa = p.sampler || {}, inp = p.input || {};
  const np = mo.noise_priors || {};
  Object.assign(s, { kind: mo.kind || 'mvtblf_plus', K: mo.K ?? 2, n_dark: mo.n_dark ?? 0, noise: mo.noise || 'smooth_max', link: mo.link || 'kasha', slack: !!mo.slack,
    deviation: !!mo.deviation, bfp: { ...(mo.bfp || {}) }, noise_priors: { fluorescence: shortAll(np.fluorescence), absorbance: shortAll(np.absorbance) },
    absorbance: !!inp.absorbance, partial: !!inp.partial, covariates: (inp.covariates || []).slice(),
    categories: JSON.parse(JSON.stringify(inp.categories || {})), eem_basis: inp.eem_basis || 'gp', priors: { ...(mo.priors || {}) }, grid: { ...(inp.grid || {}) }, basis: { ...(inp.basis || {}) },
    seed: p.seed ?? 1, title: p.title || '', allow_few: !!p.allow_few_samples, loo: p.loo !== false });
  // 1.3.0: how the points are taken; a request of an earlier version gave the spacings in nm (`grid`), kept as they were
  if (inp.points) Object.assign(s.points, inp.points);
  else if (inp.grid) Object.assign(s.points, { eem: 'steps', abs: 'steps' });
  const presets = (P.defaults && P.defaults.presets) || {};
  const hit = sa.preset ? [sa.preset] : Object.entries(presets).find(([, v]) => v.chains === sa.chains && v.warmup === sa.warmup && v.draws === sa.draws);
  if (hit) { s.preset = hit[0]; s.custom = false; } else s.custom = true;
  const base = presets[s.preset] || {};
  Object.assign(s, { chains: sa.chains ?? base.chains ?? 4, warmup: sa.warmup ?? base.warmup ?? 1000, draws: sa.draws ?? base.draws ?? 1000, adapt_delta: sa.adapt_delta ?? 0.9,
    max_treedepth: sa.max_treedepth ?? 10, keep: sa.keep ?? 400 });
  if (Array.isArray(inp.abs_range)) { s.absRange = true; [s.abs_lo, s.abs_hi] = inp.abs_range; }
  if (Array.isArray(inp.em_range)) { s.emRange = true; [s.em_lo, s.em_hi] = inp.em_range; }
  if (Array.isArray(inp.ex_range)) { s.exRange = true; [s.ex_lo, s.ex_hi] = inp.ex_range; }
  s.min_coverage = inp.min_coverage ?? 0.5;
  const b = inp.basis || {};
  if (!('kernel' in b) && ['em_lengthscale', 'ex_lengthscale', 'abs_lengthscale'].some((k) => k in b)) Object.assign(s.basis, { kernel: 'se', abs_kernel: 'se', lengths: 'given', abs_lengths: 'given' });   // a model of 1.1.0
  if (Object.keys(b).length && !('scale' in b)) s.basis.scale = 'data';            // a model before 1.4.0 chose its basis on the scale of the data
  return s;
}

/** The points are taken by the spacings of an earlier version (a model fitted before 1.3.0, read back). */
export const isLegacyPoints = (s = P.set) => s.points && (s.points.eem === 'steps' || s.points.abs === 'steps');

/** Problems of the settings of step `n` (1 to 5) the page can see itself (plain English; they block the fit).  Step 2 also takes the answer of POST /domain (too many points). */
export function stepProblems(n, s = P.set, d = P.defaults) {
  const out = [];
  const maxK = (d && d.max_K) || 8, maxDark = (d && d.max_dark) || 4;
  const whole = (x, lo, hi) => Number.isInteger(Number(x)) && Number(x) >= lo && Number(x) <= hi;
  const pairBad = (on, lo, hi) => on && !(Number.isFinite(lo) && Number.isFinite(hi) && Number(lo) < Number(hi));
  if (n === 1) {
    if (s.absorbance && d && d.absorbance && !d.absorbance.available) out.push('No included sample has an absorbance spectrum: switch the absorbance off.');
  } else if (n === 2) {
    if (pairBad(s.emRange, s.em_lo, s.em_hi)) out.push('The range of the emission must be two wavelengths, the lower first.');
    if (pairBad(s.exRange, s.ex_lo, s.ex_hi)) out.push('The range of the excitation must be two wavelengths, the lower first.');
    if (s.absorbance && pairBad(s.absRange, s.abs_lo, s.abs_hi)) out.push('The range of the absorbance must be two wavelengths, the lower first.');
    if (!(Number(s.min_coverage) >= 0.05 && Number(s.min_coverage) <= 1)) out.push('The minimum coverage of a pixel must be between 0.05 and 1.');
    const sh = (k, lo) => ['even', 'adaptive'].includes(s.points[k]) && !(Number(s.points[k + '_share']) >= lo && Number(s.points[k + '_share']) <= 1);
    if (sh('eem', 0.01)) out.push('The share of the points of the EEM kept must be between 1 % and 100 %.');
    if (s.absorbance && sh('abs', 0.02)) out.push('The share of the absorbance wavelengths kept must be between 2 % and 100 %.');
    const dm = P.domain.ans;
    if (dm && P.domain.key === domainKey() && !out.length) {
      if (dm.problem) out.push(dm.problem);
      if (s.absorbance && dm.absorbance && dm.absorbance.problem) out.push(dm.absorbance.problem);
    }
  } else if (n === 4) {
    if (!whole(s.K, 1, maxK)) out.push(`The number of classes must be a whole number from 1 to ${maxK}.`);
    if (s.absorbance && !whole(s.n_dark, 0, maxDark)) out.push(`The number of dark classes must be a whole number from 0 to ${maxDark}.`);
    if (s.custom && !(whole(s.chains, 1, 8) && whole(s.warmup, 50, 10000) && whole(s.draws, 50, 10000))) out.push('The chains (1 to 8), warm-up and kept iterations (50 to 10 000) must be whole numbers.');
  }
  return out;
}
/** Every problem of steps 1 to 4 (the first one is shown where the fit or the scan is refused). */
export function settingsIssues(s = P.set, d = P.defaults) {
  return [1, 2, 3, 4].flatMap((n) => stepProblems(n, s, d));
}

/** Problems of the scan card (plain English). */
export function scanIssues(c = P.scan.set, d = P.defaults) {
  const out = [];
  const lim = (d && d.scan) || { max_K: 5, max_seeds: 5, max_fits: 20 };
  const whole = (x, lo, hi) => Number.isInteger(Number(x)) && Number(x) >= lo && Number(x) <= hi;
  if (!c.kinds.length) out.push('Choose at least one model to compare.');
  if (!whole(c.K_min, 1, lim.max_K) || !whole(c.K_max, 1, lim.max_K)) out.push(`The numbers of classes of the scan must be whole numbers from 1 to ${lim.max_K}.`);
  else if (Number(c.K_max) < Number(c.K_min)) out.push('The largest number of classes must be at least the smallest.');
  if (c.stability && !whole(c.seeds, 2, lim.max_seeds)) out.push(`The number of seeds must be a whole number from 2 to ${lim.max_seeds}.`);
  if (!out.length && scanFits(c) > lim.max_fits) out.push(`This scan would make ${scanFits(c)} fits; at most ${lim.max_fits} are allowed. Scan fewer numbers of classes, one model, or fewer seeds.`);
  return out;
}
export const scanFits = (c = P.scan.set) => c.kinds.length * Math.max(0, Number(c.K_max) - Number(c.K_min) + 1) * (c.stability ? Number(c.seeds) : 1);
/** The body of POST /scan: the settings of the card, the models, the numbers of classes and the seeds. */
export function scanBody(c = P.scan.set) {
  return { request: requestBody(), kinds: c.kinds.slice(), K_min: Math.round(Number(c.K_min)), K_max: Math.round(Number(c.K_max)), seeds: c.stability ? Math.round(Number(c.seeds)) : 1 };
}

/** The settings the answer of POST /domain depends on. */
export function domainKey(s = P.set) {
  const b = requestBody(s);
  return JSON.stringify({ g: b.input.grid, p: b.input.points, n: b.model.noise, np: b.model.noise_priors, e: b.input.em_range, x: b.input.ex_range, a: b.input.abs_range, c: b.input.min_coverage, b: b.input.eem_basis, abs: b.input.absorbance });
}

/** The recommended request of the server (GET /defaults `recommended`: two classes, the absorbance when there is one, the quick preset, no covariates) into the card. */
export function useRecommended(d = P.defaults) {
  if (!d || !d.recommended) return false;
  P.set = settingsFromParams(d.recommended);
  prime(d, false);
  return true;
}

// ---------------------------------------------------------------- remembered per project (PUT /api/state/ui, key `mblfplus`)
export const STATE_KEY = 'mblfplus';
let loadedFor = null;
export function projectKey() { return store.project && store.project.has_data ? (store.project.dir || store.project.name || 'project') : null; }
function savedChoices() {
  const ui = store.project && store.project.state && store.project.state.ui ? store.project.state.ui[STATE_KEY] : null;
  return ui && typeof ui === 'object' ? ui : null;
}
/** Another project (or another epoch): forget the answers of the old one and read back the choices of this one. Returns true when it reset. */
export function syncProject(force = false) {
  const key = `${store.epoch}|${projectKey()}`;
  if (!force && key === loadedFor) return false;
  loadedFor = key;
  const saved = savedChoices();
  const s = freshSettings();
  if (saved && saved.set && typeof saved.set === 'object') {
    for (const [k, v] of Object.entries(saved.set)) {
      if (!(k in s)) continue;
      if (v && typeof v === 'object' && !Array.isArray(v) && s[k] && typeof s[k] === 'object' && !Array.isArray(s[k])) {
        s[k] = k === 'noise_priors' ? { fluorescence: shortAll((v || {}).fluorescence), absorbance: shortAll((v || {}).absorbance) } : { ...v };
      } else s[k] = Array.isArray(v) ? v.slice() : v;
    }
  }
  Object.assign(P, {
    set: s, primed: false, restored: !!(saved && saved.set), defaults: null, defaultsError: '',
    check: { key: '', ans: null, error: '', busy: false },
    rid: saved && typeof saved.rid === 'string' ? saved.rid : null, res: null, resRid: null, resError: '', resBusy: false, fitError: '', resStale: '',
    tab: 'classes', view: { stat: 'median', cls: 0, sample: null, part: 'fitted' }, samples: {}, methods: {},
    step: saved && Number.isInteger(saved.step) && saved.step >= 1 && saved.step <= STEPS.length ? saved.step : 1, visited: {},
    domain: { key: '', ans: null, error: '', busy: false }, preview: { key: '', ans: null, error: '', busy: false },
    tab7: 'one', tab8: 'convergence', pred: { sample: null, target: 'absorbance', stat: 'mean' },
    scan: { set: { ...freshScan(), ...(saved && saved.scan && typeof saved.scan === 'object' ? saved.scan : {}) }, rid: saved && typeof saved.scanRid === 'string' ? saved.scanRid : null,
      res: null, resRid: null, error: '', busy: false, stale: '', view: 'diff' },
  });
  if (!Array.isArray(P.scan.set.kinds)) P.scan.set.kinds = ['mvtblf_plus'];
  return true;
}
const saveChoices = debounce(() => {
  if (!projectKey() || !loadedFor) return;
  const payload = { set: JSON.parse(JSON.stringify(P.set)), rid: P.rid || null, scan: JSON.parse(JSON.stringify(P.scan.set)), scanRid: P.scan.rid || null, step: P.step };
  if (store.project && store.project.state) store.project.state.ui = { ...(store.project.state.ui || {}), [STATE_KEY]: payload };
  put('/api/state/ui', { [STATE_KEY]: payload }, { quiet: true }).catch(() => {});
}, 900);
watch(() => [JSON.stringify(P.set), P.rid, JSON.stringify(P.scan.set), P.scan.rid, P.step], () => { if (loadedFor && projectKey()) saveChoices(); });

// ---------------------------------------------------------------- the stepper (FluoViz's FpcaStepper and FpcaFrame read this context through provideFpca)
export const hasModel = () => !!(P.rid && P.res && P.resRid === P.rid);
export function goStep(n) {
  n = Math.max(1, Math.min(STEPS.length, n));
  if (n !== P.step) { P.visited[P.step] = true; P.step = n; if (typeof window !== 'undefined') window.scrollTo({ top: 0 }); }
}
/** The problems a step frame shows (steps 1 to 4; the others say what is missing in their own words). */
export const stepIssues = (n) => (n <= 4 ? stepProblems(n) : []);
/** done | todo | attention for every step button. */
export function stepStatus(n) {
  if (n <= 4) {
    if (stepIssues(n).length && (P.visited[n] || n <= P.step)) return 'attention';
    return P.visited[n] || n < P.step ? 'done' : 'todo';
  }
  if (n === 5) {
    if (jobs.fit.state.running) return 'todo';
    return hasModel() ? 'done' : 'todo';
  }
  if (!hasModel()) return 'todo';
  if ((P.res.result.stale || []).length) return 'attention';
  if (n === 8 && P.res.p.diagnostics && P.res.p.diagnostics.verdict.level === 'bad') return 'attention';
  return n === 6 || P.visited[n] || P.step === n ? 'done' : 'todo';
}
export const ctx = {
  fp: P, steps: STEPS, goStep, stepIssues, stepStatus,
  allIssues: () => [1, 2, 3, 4].flatMap((n) => stepProblems(n).map((m) => ({ step: n, message: m }))),
};
