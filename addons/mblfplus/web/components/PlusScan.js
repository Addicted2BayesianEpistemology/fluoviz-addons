// The card "How many classes, and which model": a scan (POST /scan) fits the settings of steps 1 to 4 with several numbers of classes, MvtBLF+ and / or BFP, and if asked
// several seeds, computes the leave-one-out of every fit in the engine, and saves the comparison as its own result (mblfplus-scan-N, with its own result bar).  It shows the
// verdict, a traffic-light checklist, the elpd of every fit with its standard error, and a table whose "Fit this one" puts the model and the number of classes in step 4 and opens step 5 (step 4 of the page shows this card).
import { computed, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Field, NumField, Switch, Callout, Seg } from '/static/js/components/Common.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { ResultBar } from '/static/js/components/ResultBar.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { fmtDuration } from '/static/js/util.js';
import { P, jobs, scanIssues, scanFits, settingsIssues } from './PlusState.js';
import { runScan, loadScan, forgetScan, exportScan, fitThisOne } from './PlusActions.js';
import { PlusVerdict, num, nTxt, plural } from './PlusCommon.js';

const KIND_SHORT = { mvtblf_plus: 'MvtBLF+', bfp: 'BFP' };
const STATUS = { good: 'good', warning: 'warning', critical: 'critical', unknown: 'info' };
const STATUS_WORD = { good: 'Good', warning: 'Look', critical: 'Problem', unknown: 'Note' };
const VIEWS = [{ value: 'diff', label: 'Difference to the best', title: 'The elpd of every fit minus that of the best, with the standard error of the paired difference' },
  { value: 'elpd', label: 'elpd', title: 'The elpd of every fit with its own standard error' }];
const CONV = { ok: 'passed', warn: 'warnings', bad: 'failed' };

export const PlusScanCard = {
  name: 'PlusScanCard',
  components: { Icon, Field, NumField, Switch, Callout, Seg, JobBar, ResultBar, PlotlyChart, ChartCard, PlusVerdict },
  setup() {
    const c = computed(() => P.scan.set);
    const lim = computed(() => (P.defaults && P.defaults.scan) || { max_K: 5, max_seeds: 5, max_fits: 20 });
    const running = computed(() => jobs.scan.state.running);
    const fitting = computed(() => jobs.fit.state.running);
    const engineReady = computed(() => !!(P.engine && P.engine.state === 'ready'));
    const issues = computed(() => [...settingsIssues(), ...scanIssues()]);
    const nFits = computed(() => scanFits());
    const why = computed(() => (running.value ? 'A scan is running.' : fitting.value ? 'A model is being fitted: wait until it is done.' : issues.value.length ? issues.value[0]
      : !engineReady.value ? 'The Stan engine is not ready.' : ''));
    const toggleKind = (k) => { const a = c.value.kinds, i = a.indexOf(k); if (i >= 0) a.splice(i, 1); else a.push(k); };
    const rid = computed({ get: () => P.scan.rid, set: (v) => { P.scan.rid = v; } });
    watch(() => P.scan.rid, (r) => loadScan(r), { immediate: true });
    const res = computed(() => P.scan.res);
    const p = computed(() => (res.value ? res.value.p : null));
    const rows = computed(() => (p.value ? p.value.rows : []));
    const ok = computed(() => rows.value.filter((r) => !r.error && r.loo && !r.loo.error));
    const ch = computed(() => (p.value ? p.value.choice || {} : {}));
    const checks = computed(() => (p.value ? p.value.checks : null));
    const presetWords = computed(() => { const s = P.set; return s.custom ? `${s.chains} chains of ${s.warmup} + ${s.draws}` : ((P.defaults && P.defaults.presets && P.defaults.presets[s.preset]) ? `${P.defaults.presets[s.preset].chains} chains of ${P.defaults.presets[s.preset].warmup} + ${P.defaults.presets[s.preset].draws}` : ''); });
    // the chart: one series per model, the number of classes across
    const traces = computed(() => {
      themeState.version;
      const t = tokens(), out = [], diff = P.scan.view === 'diff';
      const kinds = [...new Set(ok.value.map((r) => r.kind))];
      kinds.forEach((k, j) => {
        const rs = ok.value.filter((r) => r.kind === k);
        const y = rs.map((r) => (diff ? (r.compare ? r.compare.elpd_diff : null) : r.loo.elpd));
        const e = rs.map((r) => (diff ? (r.compare ? r.compare.se_diff : null) : r.loo.se));
        out.push({ x: rs.map((r) => r.K + (kinds.length > 1 ? (j - 0.5) * 0.08 : 0)), y, type: 'scatter', mode: 'lines+markers', name: KIND_SHORT[k] || k,
          marker: { size: rs.map((r) => (r.key === ch.value.chosen ? 14 : 9)), color: t.series[j % t.series.length], symbol: rs.map((r) => (r.key === ch.value.chosen ? 'star' : 'circle')) },
          line: { width: 1.5, color: t.series[j % t.series.length] },
          error_y: { type: 'data', array: e, thickness: 1.5, width: 5, color: withAlpha(t.series[j % t.series.length], 0.75) },
          text: rs.map((r) => r.words), hovertemplate: `%{text}: %{y:.1f} ± %{error_y.array:.1f}<extra></extra>` });
      });
      return out;
    });
    const layout = computed(() => ({ xaxis: { title: { text: 'Fluorescent classes' }, dtick: 1 },
      yaxis: { title: { text: P.scan.view === 'diff' ? 'elpd minus that of the best' : 'elpd (leave-one-out)' }, zeroline: P.scan.view === 'diff' },
      margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.3 } }));
    const table = computed(() => ({
      columns: ['model', 'classes used', 'elpd', 'SE', 'difference to the best', 'SE of the difference', 'p_loo', 'Pareto k > 0.7', 'convergence', 'widest feasible shear', 'seconds'],
      rows: rows.value.map((r) => [r.words, r.use ? r.use.used : null, r.loo ? r.loo.elpd : null, r.loo ? r.loo.se : null, r.compare ? r.compare.elpd_diff : null,
        r.compare ? r.compare.se_diff : null, r.loo ? r.loo.p_loo : null, r.loo ? r.loo.n_bad : null, r.error ? 'failed' : CONV[r.verdict.level], r.feasible ? r.feasible.median : null, r.seconds]),
    }));
    const elpdTxt = (r) => (r.loo && !r.loo.error ? `${num(r.loo.elpd, 4)} ± ${num(r.loo.se, 2)}` : '–');
    const diffTxt = (r) => (r.compare ? (r.key === ch.value.best ? 'best' : `${num(r.compare.elpd_diff, 3)} ± ${num(r.compare.se_diff, 2)}`) : '–');
    const usedTxt = (r) => (r.use ? `${r.use.used} of ${r.use.K}` + (r.use.n_dark ? `, dark ${r.use.dark_used} of ${r.use.n_dark}` : '') : '–');
    const seedTxt = (r) => (r.seeds ? `${num(r.seeds.min, 3)} (${r.seeds.n_fits} fits)` : '–');
    const seedLevel = (r) => (r.seeds ? r.seeds.level : '');
    const cavs = computed(() => [{ id: 'feasible-range', text: 'The solutions inside the feasible set of a non-negative factorisation fit equally well: no elpd can choose among them.' }]);
    function deleted(id) { forgetScan(id); }
    const stale = computed(() => (res.value ? res.value.result.stale || [] : []));
    const seconds = computed(() => (p.value && Number.isFinite(p.value.seconds) ? fmtDuration(p.value.seconds) : '–'));
    const recompute = () => { if (res.value) { const q = res.value.result.params || {}; P.scan.set = { kinds: (q.kinds || ['mvtblf_plus']).slice(), K_min: q.K_min || 1, K_max: q.K_max || 3, stability: (q.seeds || 1) > 1, seeds: Math.max(2, q.seeds || 3) }; } runScan(); };
    const secs = (x) => (Number.isFinite(x) ? fmtDuration(x) : '–');
    return { secs, P, c, lim, running, issues, nFits, why, toggleKind, rid, res, p, rows, ch, checks, traces, layout, table, elpdTxt, diffTxt, usedTxt, seedTxt, seedLevel, cavs, deleted,
      stale, seconds, recompute, presetWords, jobs, run: runScan, exportScan, fitThisOne, KIND_SHORT, STATUS, STATUS_WORD, VIEWS, CONV, num, nTxt, plural };
  },
  template: `
  <div class="card flat mblfplus-scan" data-mblfplus-scan>
    <div class="card-head"><h3><Icon name="chart-line" size="16"/> How many classes, and which model</h3></div>
    <div class="card-body col gap-12">
      <p class="fp-note">A scan fits the settings of steps 1 to 4 with several numbers of classes, one model or both, and compares the fits on the data by their <b>leave-one-out</b>: how well each fit predicts every sample when that sample is left out (elpd; higher is better). It then picks the simplest fit within one standard error of the best. Every fit takes as long as one fit with these settings ({{ presetWords }}); a quick look is usually enough to compare. The leave-one-out cannot choose among the solutions inside the feasible set: they fit equally well.</p>
      <div class="mblfplus-scan-controls">
        <Field label="Models">
          <div class="row wrap" style="gap:6px 14px">
            <label class="check" data-mblfplus-scan-kind="mvtblf_plus"><input type="checkbox" :checked="c.kinds.includes('mvtblf_plus')" @change="toggleKind('mvtblf_plus')"/> MvtBLF+</label>
            <label class="check" data-mblfplus-scan-kind="bfp"><input type="checkbox" :checked="c.kinds.includes('bfp')" @change="toggleKind('bfp')"/> BFP</label>
          </div>
        </Field>
        <Field label="From (classes)"><NumField v-model="c.K_min" :min="1" :max="lim.max_K" small data-mblfplus-scan-kmin/></Field>
        <Field label="To (classes)"><NumField v-model="c.K_max" :min="1" :max="lim.max_K" small data-mblfplus-scan-kmax/></Field>
        <Field label="Stability" help="Fit every model again with other seeds and match its classes to those of the first fit: a class that does not come back with another seed is not reproducible."><Switch v-model="c.stability" label="Check the stability with more than one seed" data-mblfplus-scan-stability/></Field>
        <Field v-if="c.stability" label="Seeds per model"><NumField v-model="c.seeds" :min="2" :max="lim.max_seeds" small data-mblfplus-scan-seeds/></Field>
      </div>
      <div class="row wrap" style="align-items:center">
        <button type="button" class="btn primary" :disabled="!!why" :title="why" data-mblfplus-scan-run @click="run"><Icon name="play" size="16"/>Compare {{ plural(nFits, 'fit') }}</button>
        <span class="muted xs" v-if="why && !running" data-mblfplus-scan-why>{{ why }}</span>
      </div>
      <JobBar :job="jobs.scan" label="Comparing the models"/>
      <Callout kind="critical" v-if="P.scan.error" data-mblfplus-scan-error>{{ P.scan.error }}</Callout>

      <ResultBar kind="mblfplus-scan" v-model="rid" noun="comparison of numbers of classes" recompute-label="Scan again with the same settings" @recompute="recompute" @deleted="deleted" data-mblfplus-scan-resultbar/>
      <p class="muted small" v-if="P.scan.busy && !res">Opening the scan …</p>
      <template v-if="res && p">
        <div class="callout warning" v-if="stale.length" data-mblfplus-scan-stale><Icon name="exclamation-triangle"/><div class="grow small"><b>The data changed since this scan<template v-if="P.scan.stale"> ({{ P.scan.stale }})</template>.</b> Scan again before relying on it.</div></div>
        <PlusVerdict v-if="checks" :level="STATUS[checks.verdict.level] || 'info'" title="Verdict." data-mblfplus-scan-verdict>{{ checks.verdict.text }}</PlusVerdict>
        <ul class="mblfplus-checklist" v-if="checks" data-mblfplus-scan-checklist>
          <li v-for="it in checks.items" :key="it.id" :data-status="it.status" :data-mblfplus-scan-check="it.id"><span class="mblfplus-light" :class="it.status" :title="STATUS_WORD[it.status]"></span><div><b>{{ it.title }}.</b> {{ it.text }}</div></li>
        </ul>
        <ChartCard v-if="traces.length" title="The leave-one-out of every fit" help="The expected log predictive density of the samples, each held out in turn (PSIS-LOO), summed over the samples; higher is better. The bars are one standard error: of the difference to the best (paired over the samples) or of the elpd itself. The star is the one-standard-error choice." :data="traces" :table="table" filename="mblfplus-scan-elpd" :export-caveats="cavs" flat>
          <template #actions><Seg v-model="P.scan.view" :options="VIEWS" small data-mblfplus-scan-view/></template>
          <PlotlyChart :data="traces" :layout="layout" :height="300"/>
        </ChartCard>
        <div class="table-wrap"><table class="table mblfplus-scan-table" data-mblfplus-scan-table>
          <thead><tr><th>Model</th><th title="How many of the fluorescent classes have a size clearly above zero">Classes used</th><th title="Expected log predictive density, leave-one-out, with its standard error; higher is better">elpd (± SE)</th>
            <th title="The elpd minus that of the best, with the standard error of the paired difference">Difference to the best</th><th title="The effective number of parameters of the leave-one-out">p_loo</th>
            <th title="Samples whose leave-one-out is unreliable (Pareto k above 0.7)">Pareto k &gt; 0.7</th><th>Convergence</th><th title="Do the chains find the same shape for every class?">Chains agree</th>
            <th title="Smallest congruence of a class with its match in the fits with other seeds (1 = the same shape)">Same with other seeds</th>
            <th title="The range of the shift between two classes of a kind, both directions, in unit shapes of the other class, with nothing negative beyond the measurement error (median over the draws); 0 = unique">Widest feasible shear</th><th>Time</th><th></th></tr></thead>
          <tbody><tr v-for="r in rows" :key="r.key" :data-mblfplus-scan-row="r.key" :class="{ on: r.key === ch.chosen }">
            <td><b>{{ r.words }}</b><span v-if="r.key === ch.chosen" class="mblfplus-badge ok" data-mblfplus-scan-chosen> choice</span><span v-if="r.key === ch.best && r.key !== ch.chosen" class="mblfplus-badge"> best elpd</span></td>
            <template v-if="r.error"><td colspan="10" class="bad wrap">{{ r.error }}</td></template>
            <template v-else>
              <td :class="r.use && r.use.empty.length ? 'warn' : ''">{{ usedTxt(r) }}</td><td data-mblfplus-scan-elpd>{{ elpdTxt(r) }}</td><td>{{ diffTxt(r) }}</td>
              <td>{{ r.loo && !r.loo.error ? num(r.loo.p_loo, 3) : '–' }}</td><td :class="r.loo && r.loo.n_bad ? 'warn' : ''">{{ r.loo && !r.loo.error ? r.loo.n_bad : '–' }}</td>
              <td :class="r.verdict.level === 'ok' ? 'ok' : r.verdict.level === 'warn' ? 'warn' : 'bad'" :title="r.verdict.items.join(' ')">{{ CONV[r.verdict.level] }}</td>
              <td :class="r.chains && r.chains.agree ? 'ok' : 'bad'" :title="r.chains ? r.chains.text : ''">{{ r.chains ? (r.chains.agree ? 'yes' : 'no') : '–' }}</td>
              <td :class="seedLevel(r) === 'good' ? 'ok' : seedLevel(r) === 'warning' ? 'warn' : seedLevel(r) === 'critical' ? 'bad' : ''" :title="r.seeds ? r.seeds.classes.map((x) => x.text).join(' ') : 'Not checked'">{{ seedTxt(r) }}</td>
              <td :title="r.feasible ? r.feasible.text : ''">{{ r.feasible ? num(r.feasible.median, 3) : '–' }}</td><td :title="'Sampling ' + secs(r.seconds_sampling) + ', leave-one-out ' + secs(r.seconds_loo)">{{ secs(r.seconds) }}</td>
            </template>
            <td><button type="button" class="btn xs" :data-mblfplus-fit-this="r.key" @click="fitThisOne(r)">Fit this one</button></td>
          </tr></tbody>
        </table></div>
        <p class="small muted">{{ p.n_samples }} samples; {{ plural(rows.length, 'model') }}<template v-if="p.seeds > 1">, each with {{ p.seeds }} seeds</template>; {{ p.sampler.chains }} chains of {{ p.sampler.warmup }} warm-up and {{ p.sampler.draws }} kept iterations per fit; the leave-one-out on at most {{ p.loo.max_draws }} draws with {{ p.loo.n_importance }} importance draws per sample; {{ seconds }} in all.
          <button type="button" class="btn quiet xs" data-mblfplus-scan-export @click="exportScan"><Icon name="download-alt" size="14"/>Download the table (CSV)</button></p>
      </template>
    </div>
  </div>`,
};
