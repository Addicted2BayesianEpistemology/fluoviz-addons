// Removals (add-on "Treatment"): the samples before and after a step, paired by a variable; the removal of every read-out; what each peak or region is made of; the differences between read-outs.
import { computed, onMounted, onActivated, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { store } from '/static/js/store.js';
import { go } from '/static/js/router.js';
import { get, post } from '/static/js/api.js';
import { debounce, loadCss } from '/static/js/util.js';
import { useJob } from '/static/js/jobs.js';
import { loadCatalogue } from '/static/js/variables.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { ChartCard, PlotlyChart } from '/static/js/plot.js';
import { Field, Seg, Callout } from '/static/js/components/Common.js';
import { VarSelect } from '/static/js/components/VarSelect.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { ResultBar } from '/static/js/components/ResultBar.js';
import { plural } from '/addon-web/common/web/words.js';
import { S, BASE, loadChoices, loadLevels, rowsOf, pc, range, pText, ReadoutPicker, Limits, Downloads, Verdict } from './components/Shared.js';

loadCss('/static/css/page-fpca.css');
loadCss(new URL('./css/treatment.css', import.meta.url).pathname);
const job = useJob();

export default {
  name: 'RemovalsPage',
  components: { Icon, ChartCard, PlotlyChart, Field, Seg, Callout, VarSelect, JobBar, ResultBar, ReadoutPicker, Limits, Downloads, Verdict },
  setup() {
    const R = S.removals;
    const body = () => ({ step: R.step, before: R.before, after: R.after, pair: R.pair, readouts: R.readouts, model: R.model, interval: R.interval, stands_for: R.model ? Object.fromEntries(Object.entries(R.stands).filter(([k, v]) => v && v <= nComp.value && R.readouts.includes(k))) : {} });
    const nComp = computed(() => { const m = S.choices && S.choices.models.find((x) => x.id === R.model); return m ? m.components : 0; });
    const places = computed(() => R.readouts.filter((k) => /^(peak|region|point|box):/.test(k)).map((k) => ({ key: k, label: ((S.choices && S.choices.readouts.find((r) => r.key === k)) || { label: k.replace(/^(point|box):/, '').replace(':', ' / ') }).label })));
    const ready = computed(() => !!(R.step && R.before && R.after && R.pair && R.before !== R.after));
    const check = debounce(async () => {
      R.check = null; R.checkError = '';
      if (!ready.value) return;
      try { R.check = await post(`${BASE}/removals/check`, { ...body(), readouts: null }, { quiet: true }); } catch (e) { R.checkError = e.message; }
    }, 200);
    async function levels() {
      R.levels = await loadLevels(R.step);
      const v = R.levels.map((l) => l.value);
      if (!v.includes(R.before)) R.before = v.length === 2 ? v[0] : null;
      if (!v.includes(R.after)) R.after = v.length === 2 ? v[1] : null;
    }
    watch(() => R.step, levels);
    watch(() => [R.step, R.before, R.after, R.pair], check);
    async function load() {
      R.error = '';
      if (!R.rid) { R.data = null; return; }
      try { const d = await get(`${BASE}/removals/${R.rid}`, null, { quiet: true }); if (d.result.id === R.rid) R.data = d; } catch (e) { R.data = null; R.error = e.message; }
    }
    watch(() => R.rid, load, { immediate: true });
    const refresh = () => { loadChoices(); loadCatalogue(); if (R.step) levels().then(check); };
    onMounted(refresh); onActivated(refresh);
    watch(() => [store.samplesRev, store.project && store.project.n_results], debounce(refresh, 300));
    async function run() { const r = await job.run(`${BASE}/removals`, body()); if (r) { if (R.rid === r.rid) load(); else R.rid = r.rid; } }
    async function recompute(cur) { const r = await job.run(`${BASE}/removals`, { ...cur.params, title: cur.title, replace: cur.id }); if (r) load(); }

    // ---- the result
    const pl = computed(() => (R.data ? R.data.payload : null));
    const eta = computed(() => rowsOf(pl.value && pl.value.removal));
    const top = computed(() => {
      const p = pl.value; if (!p) return '';
      const f = p.selectivity ? p.selectivity.features.filter((x) => x.mixed) : [], rev = p.contrasts.filter((c) => c.reversed);
      const a = `${plural(p.pairs.length, 'pair')} from ${p.step.before} to ${p.step.after}.`;
      const b = f.length ? ` ${f.map((x) => x.label).join(', ')}: no component gives ${pc(p.min_share)} of the signal, so ${f.length === 1 ? 'its removal is' : 'their removals are'} the removal of a mixture.` : '';
      const c = rev.length ? ` ${plural(rev.length, 'difference')} between read-outs ${rev.length === 1 ? 'has' : 'have'} the opposite sign of the difference between the components they stand for.` : '';
      return a + b + c;
    });
    const level = computed(() => (pl.value && pl.value.contrasts.some((c) => c.reversed) ? 'warning' : 'info'));
    const plotCaveats = computed(() => (pl.value ? pl.value.caveats.filter((c) => ['removal-weighted-mean', 'removal-pairs'].includes(c.id) && !c.subject) : []));
    const traces = computed(() => {
      const p = pl.value; if (!p) return [];
      themeState.version;                                                  // eslint-disable-line no-unused-expressions
      const t = tokens(), x = [], y = [], text = [], n = eta.value.length;
      p.readouts.forEach((r, j) => eta.value.forEach((row, k) => { x.push(j + (n > 1 ? (k / (n - 1) - 0.5) * 0.36 : 0)); y.push(row[j] === null ? null : 100 * row[j]); text.push(`${r.label} · ${p.pairs[k].name}`); }));
      const m = p.readouts.map((r) => r.summary);
      return [
        { type: 'scatter', mode: 'markers', name: 'One pair', x, y, text, hovertemplate: '%{text}: %{y:.1f} %<extra></extra>', marker: { size: 6, color: withAlpha(t.series[0], 0.45) } },
        { type: 'scatter', mode: 'markers', name: 'Mean and 95 % interval', x: p.readouts.map((_, j) => j), y: m.map((s) => (s.mean === null ? null : 100 * s.mean)), text: p.readouts.map((r) => r.label), hovertemplate: '%{text}: mean %{y:.1f} %<extra></extra>',
          marker: { size: 10, symbol: 'diamond', color: t.text }, error_y: { type: 'data', symmetric: false, array: m.map((s) => (s.hi === null ? 0 : 100 * (s.hi - s.mean))), arrayminus: m.map((s) => (s.lo === null ? 0 : 100 * (s.mean - s.lo))), color: t.text, thickness: 1.6, width: 6 } }];
    });
    const layout = computed(() => (pl.value ? { xaxis: { tickvals: pl.value.readouts.map((_, j) => j), ticktext: pl.value.readouts.map((r) => r.label), range: [-0.5, pl.value.readouts.length - 0.5], automargin: true }, yaxis: { title: { text: 'removal (%)' }, zeroline: true }, showlegend: true, legend: { orientation: 'h', yanchor: 'bottom', y: 1.02 } } : {}));
    const table = computed(() => (pl.value ? { columns: ['read-out', 'pair', 'removal'], rows: pl.value.readouts.flatMap((r, j) => eta.value.map((row, k) => [r.label, pl.value.pairs[k].name, row[j]])) } : null));
    const sel = computed(() => (pl.value ? pl.value.selectivity : null));
    const shareTraces = computed(() => {
      const s = sel.value; if (!s) return [];
      themeState.version;                                                  // eslint-disable-line no-unused-expressions
      const t = tokens();
      return s.model.components.map((c, k) => ({ type: 'bar', orientation: 'h', name: `${c.name} (Ex ${c.ex.toFixed(0)} / Em ${c.em.toFixed(0)})`, y: s.features.map((f) => f.label), x: s.features.map((f) => (f.median[k] === null ? null : 100 * f.median[k])),
        marker: { color: t.series[k % 8], line: { color: t.surface, width: 1.5 } }, customdata: s.features.map((f) => [100 * f.lo[k], 100 * f.hi[k]]), hovertemplate: `${c.name} in %{y}: %{x:.0f} % of the signal (pairs: %{customdata[0]:.0f} to %{customdata[1]:.0f} %)<extra></extra>` }));
    });
    const shareLayout = { barmode: 'stack', xaxis: { title: { text: 'share of the signal before the step (%)' }, range: [0, 100] }, yaxis: { autorange: 'reversed', automargin: true }, showlegend: true, legend: { orientation: 'h', yanchor: 'bottom', y: 1.02 } };
    const featureOf = (j) => (sel.value ? sel.value.features.find((f) => f.column === j) : null);
    const shareCaveats = computed(() => (pl.value ? pl.value.caveats.filter((c) => ['share-convention', 'selectivity-model'].includes(c.id)) : []));
    const contrasts = computed(() => (pl.value ? [...pl.value.contrasts].sort((a, b) => (a.kind === 'features' ? 0 : 1) - (b.kind === 'features' ? 0 : 1)) : []));
    const contrastCaveat = computed(() => (pl.value ? pl.value.caveats.find((c) => c.id === 'removal-contrast') : null));
    return { S, R, job, nComp, places, ready, run, recompute, pl, top, level, traces, layout, table, plotCaveats, sel, shareTraces, shareLayout, shareCaveats, featureOf, contrasts, contrastCaveat, pc, range, pText, plural, go };
  },
  template: `
  <div class="tr-page" data-tr-page="removals" :data-busy="job.state.running ? '1' : '0'">
    <div class="page-head"><div><h1 class="h1">Removals (add-on) <span class="fp-exp">add-on</span></h1>
      <p class="lead">How much of every signal a treatment step takes away, from samples taken before and after it. Peaks and regions collect several fluorophores, so with a PARAFAC model the page also says what each of them is made of.</p></div>
      <div class="row"><button type="button" class="btn quiet sm" data-tr-howto @click="go('/help', { tab: 'addon:treatment:treatment', topic: 'removals' })"><Icon name="question-circle" size="16"/>How to read this</button></div></div>
    <ResultBar kind="treatment-removals" v-model="R.rid" noun="removal table" @recompute="recompute"/>
    <JobBar v-if="job.state.running" :job="job" label="Computing the removals"/>
    <Callout kind="critical" v-if="S.choicesError">{{ S.choicesError }}</Callout>

    <div class="tr-two">
      <div class="card"><div class="card-head"><h3>The samples</h3></div><div class="card-body col gap-12">
        <Field label="Variable of the step" help="The variable that tells the samples before the step from those after it, for example the sampling point."><VarSelect v-model="R.step" small placeholder="Choose a variable …" data-tr-step/></Field>
        <div class="row wrap" style="gap:12px" v-if="R.step">
          <Field label="Before the step" style="flex:1;min-width:150px"><select class="select sm" v-model="R.before" data-tr-before><option :value="null" disabled>Choose …</option><option v-for="l in R.levels" :key="l.value" :value="l.value">{{ l.value }} ({{ l.n }})</option></select></Field>
          <Field label="After the step" style="flex:1;min-width:150px"><select class="select sm" v-model="R.after" data-tr-after><option :value="null" disabled>Choose …</option><option v-for="l in R.levels" :key="l.value" :value="l.value">{{ l.value }} ({{ l.n }})</option></select></Field></div>
        <Field label="Pair the samples by" help="Samples with the same value belong together: a date, a campaign, a plant."><VarSelect v-model="R.pair" small placeholder="Choose a variable …" data-tr-pair/></Field>
        <p class="small" style="margin:0" v-if="R.check" data-tr-check><b>{{ plural(R.check.n_pairs, 'pair') }}</b>.<template v-if="R.check.averaged"> {{ plural(R.check.averaged, 'pair') }} with more than one sample on a side: their signals are averaged.</template><template v-if="R.check.alone.length"> Without a partner, and left out: {{ R.check.alone.slice(0, 6).join(', ') }}{{ R.check.alone.length > 6 ? ' and ' + (R.check.alone.length - 6) + ' more' : '' }}.</template></p>
        <p class="small" style="margin:0;color:var(--st-critical-ink)" v-if="R.checkError" role="alert">{{ R.checkError }}</p>
      </div></div>
      <div class="card"><div class="card-head"><h3>The read-outs</h3></div><div class="card-body col gap-12">
        <ReadoutPicker :page="R"/>
        <details class="tr-stands" v-if="nComp && places.length > 1"><summary class="small">Component each peak or region stands for</summary>
          <p class="fp-note">Used for the differences below. By default it is the component with the largest share. If you read a peak as another one, choose that one, and the page says whether the peak can bear it.</p>
          <div class="row wrap" style="gap:8px 14px"><Field v-for="q in places" :key="q.key" :label="q.label"><select class="select sm" v-model="R.stands[q.key]" :data-tr-stands="q.key"><option :value="undefined">Its main component</option><option v-for="k in nComp" :key="k" :value="k">C{{ k }}</option></select></Field></div></details>
        <Field label="Interval of the mean" help="Student's t assumes that the removals of the pairs scatter normally around their mean. The bootstrap draws the pairs again; with fewer than about ten pairs it is too narrow."><Seg v-model="R.interval" small :options="[{ value: 't', label: 'Student’s t' }, { value: 'bootstrap', label: 'Bootstrap over pairs' }]"/></Field>
        <div><button type="button" class="btn primary" :disabled="!ready || !R.readouts.length || job.state.running" @click="run" data-tr-run><Icon name="play" size="16"/>Compute the removals</button></div>
      </div></div>
    </div>
    <Callout kind="critical" v-if="job.state.error || R.error" data-tr-error>{{ job.state.error || R.error }}</Callout>

    <div class="col gap-12" v-if="pl" data-tr-result>
      <Verdict :level="level">{{ top }}</Verdict>
      <ChartCard title="Removal of every read-out" :data="traces" :table="table" filename="removals" :caveats="plotCaveats" help="A dot is one pair, the diamond the mean over the pairs with its 95 % interval. A negative removal means that the signal rose."><PlotlyChart :data="traces" :layout="layout" :height="380"/></ChartCard>
      <div class="card"><div class="card-head"><h3>Summary</h3></div><div class="table-wrap"><table class="table" data-tr-summary><thead><tr><th>Read-out</th><th class="num">Pairs</th><th class="num">Mean removal</th><th>95 % interval</th><th class="num">Median</th><template v-if="sel"><th>Main component</th><th class="num">Its removal</th><th class="num tr-wrap">Expected from the components</th></template></tr></thead>
        <tbody><tr v-for="(r, j) in pl.readouts" :key="r.key"><td><b>{{ r.label }}</b><div class="muted xs" v-if="r.where">{{ r.where }}</div></td><td class="num">{{ r.summary.n }}</td><td class="num">{{ pc(r.summary.mean) }}</td><td>{{ range(r.summary.lo, r.summary.hi) }}</td><td class="num">{{ pc(r.summary.median) }}</td>
          <template v-if="sel"><template v-if="featureOf(j) && featureOf(j).main !== null"><td>C{{ featureOf(j).main + 1 }}, {{ pc(featureOf(j).main_share) }} of the signal<span v-if="featureOf(j).mixed" class="tr-mixed" v-tip="'No component gives most of the signal: this is the removal of a mixture.'"> mixed</span></td><td class="num">{{ pc(featureOf(j).main_removal) }}</td><td class="num">{{ pc(featureOf(j).expected_mean) }}</td></template><td v-else colspan="3" class="muted">–</td></template></tr></tbody></table></div></div>
      <template v-if="sel && sel.features.length">
        <ChartCard title="What each peak or region is made of" :data="shareTraces" filename="removals-shares" :caveats="shareCaveats" help="The share of every component of the model in the signal of the read-out before the step: the median over the pairs. These shares are the weights with which the removals of the components add up to the removal of the read-out."><PlotlyChart :data="shareTraces" :layout="shareLayout" :height="130 + 44 * sel.features.length"/></ChartCard>
        <Callout kind="warning" v-for="f in sel.features.filter((x) => x.poorly_described)" :key="f.key">The components of the model give {{ pc(f.coverage) }} of the measured signal of {{ f.label }}, so its shares are only a rough guide.</Callout>
        <Callout kind="warning" v-if="sel.model.stale">The data changed after the PARAFAC model was computed: fit or apply it again before you use the shares.</Callout>
      </template>
      <div class="card" v-if="contrasts.length"><div class="card-head"><h3>Differences between read-outs</h3></div><div class="card-body" style="padding-bottom:0"><p class="fp-note">Is one read-out removed more than another? Each row is the mean difference over the pairs. The p-value is adjusted for the number of rows (Holm); the intervals are not.<template v-if="sel"> The damping says how much of the difference between the two components is left in the difference between the two read-outs: 1 is all of it, 0 none, and below 0 it points the other way.</template></p></div>
        <div class="table-wrap" style="max-height:420px"><table class="table" data-tr-contrasts><thead><tr><th>Difference</th><th class="num">Mean</th><th>95 % interval</th><th class="num">p (adjusted)</th><template v-if="sel"><th class="num">Damping</th><th>Components</th><th class="num">Their difference</th></template></tr></thead>
          <tbody><tr v-for="c in contrasts" :key="c.label" :class="{ 'tr-rev': c.reversed }"><td><b>{{ c.label }}</b></td><td class="num">{{ pc(c.mean, 1) }}</td><td>{{ range(c.lo, c.hi, (v) => pc(v, 1)) }}</td><td class="num">{{ pText(c.p_holm) }}</td>
            <template v-if="sel"><template v-if="c.alpha !== null"><td class="num">{{ c.alpha.toFixed(2).replace('-', '−') }}</td><td>{{ c.components }}<b v-if="c.reversed"> · opposite sign</b></td><td class="num">{{ pc(c.component_mean, 1) }}</td></template><td v-else colspan="3" class="muted">{{ c.same_component ? 'both stand for the same component' : '–' }}</td></template></tr></tbody></table></div>
        <div class="card-body" v-if="contrastCaveat"><p class="small tr-warn" style="margin:0"><Icon name="exclamation-triangle" size="15"/> {{ contrastCaveat.text }}</p></div></div>
      <Limits :items="pl.caveats"/>
      <div class="card"><div class="card-head"><h3>Downloads</h3></div><div class="card-body"><p class="fp-note">Every file comes with a notes file that carries the limits above. The removals are also variables of the project, on the samples after the step.</p>
        <Downloads page="removals" :rid="R.rid" :items="[{ what: 'summary', label: 'Summary (CSV)' }, { what: 'pairs', label: 'Every pair (CSV)' }, { what: 'contrasts', label: 'Differences (CSV)' }, ...(sel ? [{ what: 'shares', label: 'Shares (CSV)' }] : [])]"/></div></div>
    </div>
  </div>`,
};
