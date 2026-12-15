// Everything the page Non-negative latent classes asks the server for.  Every answer is checked against a sequence number, so a quick second request is never overwritten by an
// older answer.
import { markRaw } from 'vue';
import { get, post, del, download } from '/static/js/api.js';
import { store, toast } from '/static/js/store.js';
import { loadCatalogue } from '/static/js/variables.js';
import { P, jobs, BASE, requestBody, prime, settingsIssues, stepProblems, settingsFromParams, scanBody, scanIssues, domainKey, goStep } from './PlusState.js';

const enc = encodeURIComponent;

// ---------------------------------------------------------------- the Stan engine
export async function loadEngine() {
  try { P.engine = markRaw(await get(`${BASE}/engine`, null, { quiet: true })); P.engineError = ''; }
  catch (e) { P.engineError = e.message || 'The state of the Stan engine could not be read.'; }
  return P.engine;
}
export async function prepareEngine() {
  const res = await jobs.engine.run(`${BASE}/engine/prepare`, {}, { quiet: true });
  if (!res) {
    if (jobs.engine.state.cancelled) toast('Cancelled: the Stan engine was not prepared, nothing was changed.', 'info', '', 4000);
    else toast(jobs.engine.state.error || 'The Stan engine could not be prepared.', 'warn', '', 9000);
  } else toast('The Stan engine is ready.', 'ok', '', 4000);
  return loadEngine();
}
export async function removeEngine() {
  try {
    P.engine = markRaw(await del(`${BASE}/engine`, { quiet: true }));
    P.engineError = '';
    toast('The Stan engine was removed. It is prepared again the next time you fit a model.', 'ok', '', 5000);
  } catch (e) { P.engineError = e.message || 'The Stan engine could not be removed.'; }
  return P.engine;
}

// ---------------------------------------------------------------- the facts about the data, and the check of a request
export async function loadDefaults() {
  if (!store.project || !store.project.has_data) return null;
  try {
    const d = markRaw(await get(`${BASE}/defaults`, null, { quiet: true }));
    P.defaults = d; P.defaultsError = '';
    if (d.engine) P.engine = markRaw(d.engine);
    prime(d);
    const keys = new Set([...(d.covariates || []).map((c) => c.key), ...(d.categories || []).filter((c) => c.usable).map((c) => c.key)]);
    P.set.covariates = P.set.covariates.filter((k) => keys.has(k));
    P.set.categories = Object.fromEntries(Object.entries(P.set.categories || {}).filter(([k]) => keys.has(k)));
    if (!(d.absorbance && d.absorbance.available)) P.set.absorbance = false;
  } catch (e) { P.defaultsError = e.message || 'The facts about the data could not be read.'; }
  return P.defaults;
}

const checkKey = (b) => JSON.stringify({ model: b.model, input: b.input, allow: b.allow_few_samples });
export const currentCheckKey = () => checkKey(requestBody());
let checkSeq = 0;
export async function runCheck() {
  if (!store.project || !store.project.has_data || !P.defaults || settingsIssues().length) return null;
  const body = requestBody(), key = checkKey(body);
  if (P.check.key === key && (P.check.ans || P.check.busy || P.check.error)) return P.check.ans;
  const my = ++checkSeq;
  P.check = { key, ans: null, error: '', busy: true };
  try {
    const ans = await post(`${BASE}/check`, body, { quiet: true });
    if (my !== checkSeq) return null;
    P.check = { key, ans: markRaw(ans), error: '', busy: false };
    return ans;
  } catch (e) {
    if (my === checkSeq) P.check = { key, ans: null, error: e.message || 'The settings could not be checked.', busy: false };
    return null;
  }
}

// ---------------------------------------------------------------- step 2: the domain (POST /domain), step 3: the first basis functions (POST /basis-preview)
let domSeq = 0;
export async function loadDomain() {
  if (!store.project || !store.project.has_data || !P.defaults) return null;
  const pre = [1, 2].flatMap((n) => stepProblems(n)).filter((t) => !/points|wavelengths between/.test(t));
  const key = domainKey();
  if (pre.length) { P.domain = { key, ans: null, error: '', busy: false }; return null; }
  if (P.domain.key === key && (P.domain.ans || P.domain.busy || P.domain.error)) return P.domain.ans;
  const my = ++domSeq;
  P.domain = { key, ans: P.domain.ans, error: '', busy: true };
  try {
    const ans = await post(`${BASE}/domain`, requestBody(), { quiet: true });
    if (my !== domSeq) return null;
    P.domain = { key, ans: markRaw(ans), error: '', busy: false };
    return ans;
  } catch (e) {
    if (my === domSeq) P.domain = { key, ans: null, error: e.message || 'The domain could not be read.', busy: false };
    return null;
  }
}
let prevSeq = 0;
export async function loadPreview(n = 6) {
  if (!store.project || !store.project.has_data || !P.defaults || settingsIssues().length) return null;
  const key = checkKey(requestBody()) + `|${n}`;
  if (P.preview.key === key && (P.preview.ans || P.preview.busy || P.preview.error)) return P.preview.ans;
  const my = ++prevSeq;
  P.preview = { key, ans: null, error: '', busy: true };
  try {
    const ans = await post(`${BASE}/basis-preview?n=${n}`, requestBody(), { quiet: true });
    if (my !== prevSeq) return null;
    P.preview = { key, ans: markRaw(ans), error: '', busy: false };
    return ans;
  } catch (e) {
    if (my === prevSeq) P.preview = { key, ans: null, error: e.message || 'The basis functions could not be drawn.', busy: false };
    return null;
  }
}
export const currentPreviewKey = (n = 6) => checkKey(requestBody()) + `|${n}`;

// ---------------------------------------------------------------- fitting
export async function runFit(body = null, { replace = null } = {}) {
  P.fitError = '';
  if (!body) {
    const issues = settingsIssues();
    if (issues.length) { P.fitError = issues[0]; return null; }
  }
  const res = await jobs.fit.run(`${BASE}/fit`, { ...(body || requestBody()), ...(replace ? { replace } : {}) }, { quiet: true });
  if (!res) {
    if (jobs.fit.state.cancelled) toast('Cancelled: the sampler was stopped and nothing was saved.', 'info', '', 3500);
    else { P.fitError = jobs.fit.state.error || 'The model could not be fitted.'; toast(P.fitError, 'warn', '', 9000); }
    return null;
  }
  P.rid = res.rid;
  await loadResult(res.rid, true);
  loadCatalogue(true);
  if (!replace && P.step === 5) goStep(6);
  return res;
}
export function cancelFit() { if (jobs.fit.state.running) jobs.fit.cancel(); }

// ---------------------------------------------------------------- a fitted model
let resSeq = 0;
export async function loadResult(rid = P.rid, force = false) {
  if (!rid) { P.res = null; P.resRid = null; P.resError = ''; return null; }
  if (!force && P.resRid === rid && P.res) return P.res;
  const my = ++resSeq;
  P.resBusy = true;
  try {
    const r = await get(`${BASE}/${enc(rid)}`, null, { quiet: true });
    if (my !== resSeq) return null;
    if (P.resRid !== rid) { P.view.sample = null; P.view.cls = 0; P.samples = {}; if (!r.payload.covariates.length && P.tab === 'covariates') P.tab = 'classes'; }
    P.res = markRaw({ result: r.result, p: r.payload });
    P.resRid = rid; P.resError = ''; P.resStale = r.stale_words || '';
    return P.res;
  } catch (e) {
    if (my !== resSeq) return null;
    P.res = null; P.resRid = null;
    if (e.status === 404 && P.rid === rid) { P.rid = null; P.resError = ''; }            // (a model remembered for this project that was deleted since: the bar picks another)
    else P.resError = e.message || 'This model could not be opened.';
    return null;
  } finally { if (my === resSeq) P.resBusy = false; }
}

/** One sample of the open model (asked once, kept): `{data, error, busy}`. */
export function loadSample(sid) {
  const rid = P.resRid;
  if (!rid || !sid) return null;
  const key = `${rid}|${sid}`;
  const hit = P.samples[key];
  if (hit && (hit.data || hit.busy)) return hit;
  P.samples[key] = { data: null, error: '', busy: true };
  const cur = P.samples[key];
  get(`${BASE}/${enc(rid)}/sample/${enc(sid)}`, null, { quiet: true })
    .then((d) => { cur.data = markRaw(d); })
    .catch((e) => { cur.error = e.message || 'This sample could not be read.'; })
    .finally(() => { cur.busy = false; });
  return cur;
}

/** Something of the open model asked once and kept under `${rid}|${what}` (`{data, error, busy}`); `again` asks once more. */
function keep(what, url, params, again = false) {
  const rid = P.resRid;
  if (!rid) return null;
  const key = `${rid}|${what}`;
  const hit = P.samples[key];
  if (hit && !again && (hit.data || hit.busy || hit.error)) return hit;
  P.samples[key] = { data: hit && again ? hit.data : null, error: '', busy: true };
  const cur = P.samples[key];
  get(`${BASE}/${enc(rid)}/${url}`, params, { quiet: true })
    .then((d) => { cur.data = markRaw(d); })
    .catch((e) => { cur.error = e.message || 'This could not be read.'; })
    .finally(() => { cur.busy = false; });
  return cur;
}

/** The samples of the project that are not in the open model, scored against it (GET /{rid}/projection). */
export const loadProjection = (again = false) => keep('#projection', 'projection', null, again);

/** One sample of the open model with `target` (absorbance | fluorescence) predicted from the other measurement (GET /{rid}/sample/{sid}?predict=target). */
export const loadPrediction = (sid, target = 'absorbance') => (sid ? keep(`${sid}|#predict:${target}`, `sample/${enc(sid)}`, { predict: target }) : null);

/** A model was deleted in the result bar: forget what the page kept of it. */
export function forgetResult(rid) {
  for (const k of Object.keys(P.samples)) if (k.startsWith(`${rid}|`)) delete P.samples[k];
  delete P.methods[rid];
  if (P.resRid === rid) { P.res = null; P.resRid = null; P.resError = ''; P.resStale = ''; }
  if (P.rid === rid) P.rid = null;
}

const EXT = { csv: 'csv', npz: 'npz', zip: 'zip', txt: 'txt' };
/** A download of the open model: what = scores | classes | spectra | covariates | noise | diagnostics | samples | draws | openfluor; format = csv | npz | zip | txt;
 *  extra: more query fields (openfluor: name, creator, email, doi, reference, unit, fluorometer, description, sources, ecozones). */
export function exportFile(what = 'scores', format = 'csv', extra = {}) {
  const rid = P.resRid;
  const more = Object.entries(extra || {}).filter(([, v]) => v !== '' && v != null).map(([k, v]) => `&${enc(k)}=${enc(v)}`).join('');
  if (rid) download(`${BASE}/${enc(rid)}/export?what=${enc(what)}&format=${enc(format)}${more}`, `${rid}_${what}.${EXT[format] || format}`);
}

/** Level a of the category covariate key against level b (null = the average of the levels): GET /{rid}/contrast. */
export const loadContrast = (key, a, b = null, rid = P.resRid) =>
  get(`${BASE}/${enc(rid)}/contrast?key=${enc(key)}&a=${enc(a)}${b == null || b === '' ? '' : `&b=${enc(b)}`}`, null, { quiet: true }).then(markRaw);
/** What the open model can be compared with (GET /{rid}/compare), and the comparison itself (POST: {parafac: rid} | {table_text, table_name}). */
export const loadCompareOptions = (rid = P.resRid) => get(`${BASE}/${enc(rid)}/compare`, null, { quiet: true }).then(markRaw);
export const runCompare = (body, rid = P.resRid) => post(`${BASE}/${enc(rid)}/compare`, body, { quiet: true }).then(markRaw);
export const exportScores = () => exportFile('scores', 'csv');

/** The methods paragraph of the open model (asked once, kept). */
export function loadMethods(rid = P.resRid) {
  if (!rid) return null;
  const hit = P.methods[rid];
  if (hit && (hit.data || hit.busy)) return hit;
  P.methods[rid] = { data: null, error: '', busy: true };
  const cur = P.methods[rid];
  get(`${BASE}/${enc(rid)}/methods`, null, { quiet: true })
    .then((d) => { cur.data = markRaw(d); })
    .catch((e) => { cur.error = e.message || 'The methods paragraph could not be written.'; })
    .finally(() => { cur.busy = false; });
  return cur;
}

// ---------------------------------------------------------------- the scan: how many classes, which model (POST /scan, results mblfplus-scan-N)
export async function runScan() {
  P.scan.error = '';
  const issues = [...settingsIssues(), ...scanIssues()];
  if (issues.length) { P.scan.error = issues[0]; return null; }
  const res = await jobs.scan.run(`${BASE}/scan`, scanBody(), { quiet: true });
  if (!res) {
    if (jobs.scan.state.cancelled) toast('Cancelled: the scan was stopped and nothing was saved.', 'info', '', 3500);
    else { P.scan.error = jobs.scan.state.error || 'The scan could not be run.'; toast(P.scan.error, 'warn', '', 9000); }
    return null;
  }
  P.scan.rid = res.rid;
  await loadScan(res.rid, true);
  return res;
}
export function cancelScan() { if (jobs.scan.state.running) jobs.scan.cancel(); }

let scanSeq = 0;
export async function loadScan(rid = P.scan.rid, force = false) {
  if (!rid) { P.scan.res = null; P.scan.resRid = null; return null; }
  if (!force && P.scan.resRid === rid && P.scan.res) return P.scan.res;
  const my = ++scanSeq;
  P.scan.busy = true;
  try {
    const r = await get(`${BASE}/scan/${enc(rid)}`, null, { quiet: true });
    if (my !== scanSeq) return null;
    P.scan.res = markRaw({ result: r.result, p: r.payload });
    P.scan.resRid = rid; P.scan.error = ''; P.scan.stale = r.stale_words || '';
    return P.scan.res;
  } catch (e) {
    if (my !== scanSeq) return null;
    P.scan.res = null; P.scan.resRid = null;
    if (e.status === 404 && P.scan.rid === rid) P.scan.rid = null;
    else P.scan.error = e.message || 'This scan could not be opened.';
    return null;
  } finally { if (my === scanSeq) P.scan.busy = false; }
}
export function forgetScan(rid) {
  if (P.scan.resRid === rid) { P.scan.res = null; P.scan.resRid = null; P.scan.stale = ''; }
  if (P.scan.rid === rid) P.scan.rid = null;
}
export function exportScan() {
  const rid = P.scan.resRid;
  if (rid) download(`${BASE}/scan/${enc(rid)}/export`, `${rid}.csv`);
}
/** "Fit this one": the settings that were scanned, with the model and the number of classes of one line, into steps 1 to 4; then step 5. */
export function fitThisOne(row) {
  if (!P.scan.res) return;
  const s = settingsFromParams((P.scan.res.result.params || {}).request || {});
  Object.assign(s, { kind: row.kind, K: row.K, title: '' });
  if (row.kind !== 'bfp') Object.assign(s, { slack: false, deviation: false });
  P.set = s;
  prime(P.defaults);
  goStep(5);
  toast(`The settings of the scan with ${row.words} are in steps 1 to 4. Check the length of the sampling (step 4) and press Fit the model.`, 'info', '', 6000);
}

/** "Use the recommended settings" (step 1): the recommended request of the server into steps 1 to 4, then step 5 to fit it. */
export function useRecommendedAndGo() {
  if (!P.defaults || !P.defaults.recommended) return false;
  P.set = settingsFromParams(P.defaults.recommended);
  prime(P.defaults, false);
  goStep(5);
  toast('The recommended settings are in steps 1 to 4: MvtBLF+ with 2 classes, the absorbance when there is one, a quick look, no covariates. Press Fit the model when the summary is right.', 'info', '', 6000);
  return true;
}

/** The settings of the open model back into steps 1 to 4. */
export function useSettingsOf(res = P.res, step = 1) {
  if (!res) return;
  P.set = settingsFromParams(res.result.params || {});
  prime(P.defaults);
  goStep(step);
  toast('The settings of this model are in steps 1 to 4.', 'info', '', 3500);
}
