// Everything the page Non-negative latent classes asks the server for.  Every answer is checked against a sequence number, so a quick second request is never overwritten by an
// older answer.
import { markRaw } from 'vue';
import { get, post, del, download } from '/static/js/api.js';
import { store, toast } from '/static/js/store.js';
import { loadCatalogue } from '/static/js/variables.js';
import { P, jobs, BASE, requestBody, prime, settingsIssues } from './PlusState.js';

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
    const keys = new Set((d.covariates || []).map((c) => c.key));
    P.set.covariates = P.set.covariates.filter((k) => keys.has(k));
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
    P.resRid = rid; P.resError = '';
    return P.res;
  } catch (e) {
    if (my === resSeq) { P.res = null; P.resRid = null; P.resError = e.message || 'This model could not be opened.'; }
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

export function exportScores() {
  const rid = P.resRid;
  if (rid) download(`${BASE}/${enc(rid)}/export`, `${rid}_scores.csv`);
}
