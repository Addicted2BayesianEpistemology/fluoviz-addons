// Step 6 of the page Non-negative latent classes: a fitted model in five tabs (Classes, Scores, Covariates, Measurement error, Samples) and the box "What this cannot
// tell you"; PlusLeftOut (the samples not in the fit) is shown in step 7.  Every chart and EEM carries the caveats of the result into its exports (PNG line, notes beside the CSV, caption of .rds / .fig).
import { computed, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Callout, Tabs, Seg } from '/static/js/components/Common.js';
import { EEMView } from '/static/js/components/EEMView.js';
import { DataTable } from '/static/js/components/DataTable.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { fmtDuration } from '/static/js/util.js';
import { toast } from '/static/js/store.js';
import { P, jobs, settingsFromParams, prime, goStep } from './PlusState.js';
import { loadSample, loadProjection, exportScores, exportFile } from './PlusActions.js';
import { PlusCategoryEffects } from './PlusCategories.js';
import { PlusCompare } from './PlusCompare.js';
import { PlusStat, PlusVerdict, PlusSection, PlusBands, PlusInterval, PlusGate, PlusStaleNote, nd, col, img, arr, axesOf, num, ivl, ivlPct, pct, nTxt, plural, levelOf, bandTraces } from './PlusCommon.js';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';

const MODE_NICE = { fluorescence: 'Fluorescence (EEM)', absorbance: 'Absorbance' };
const FEASIBLE_WORDS = 'A non-negative factorisation is not unique: a range of class shapes and scores (the feasible set) describes the data equally well, and inside it the prior decides.';
const SLACK_LEVEL = { one: 'good', group: 'warning', undecided: 'note' };
const SLACK_TITLE = { one: 'One fluorophore.', group: 'A group of fluorophores.', undecided: 'Undecided.' };
/** The caveats of the open result (for the exports of every chart), with those of one class when it may be empty. */
const cavs = (p, c = null) => [...(p.caveats || []), ...(c && c.empty ? [{ id: 'empty-class', text: `The size of ${c.name.toLowerCase()} may be zero: this picture is drawn from the prior.` }] : [])];

// ---------------------------------------------------------------- classes
const STATS = [{ value: 'q05', label: '5 %', title: 'The lower end of the 90 % interval at every point' }, { value: 'median', label: 'Median', title: 'The posterior median at every point' },
  { value: 'q95', label: '95 %', title: 'The upper end of the 90 % interval at every point' }];

const PlusClasses = {
  name: 'PlusClasses',
  components: { Icon, Seg, Callout, EEMView, PlusBands, PlusInterval, PlusStat, PlusSection, PlusVerdict, PlusCompare },
  setup() {
    const p = computed(() => P.res.p);
    const ax = computed(() => axesOf(p.value));
    const classes = computed(() => p.value.classes);
    const fluo = computed(() => classes.value.filter((c) => !c.dark));
    const options = computed(() => classes.value.map((c, i) => ({ value: i, label: c.name })));
    const cur = computed(() => classes.value[Math.min(P.view.cls, classes.value.length - 1)]);
    const modeOf = (c, name) => (c.modes || []).find((m) => m.name === name && m.present);
    const picture = (c, stat = 'median') => { const m = modeOf(c, 'fluorescence'); return m ? img(m[stat]) : null; };
    const absItems = computed(() => { const m = modeOf(cur.value, 'absorbance'); return m ? [{ x: ax.value.wl, q05: m.q05, median: m.median, q95: m.q95, name: cur.value.name }] : null; });
    const spectra = computed(() => {
      const c = cur.value;
      if (!c.emission) return null;
      const t = tokens();
      return [{ x: c.emission.x, q05: c.emission.q05, median: c.emission.median, q95: c.emission.q95, name: 'Emission', colour: t.series[0] },
        { x: c.excitation.x, q05: c.excitation.q05, median: c.excitation.median, q95: c.excitation.q95, name: 'Excitation', colour: t.series[1] }];
    });
    const bfp = computed(() => p.value.model.kind === 'bfp');
    const fname = (c) => 'mblfplus-' + c.name.split(' ').join('-').toLowerCase();
    const use = computed(() => p.value.use || null);
    const hItems = computed(() => { const h = cur.value.deviation; return h ? [{ x: h.x, q05: h.q05, median: h.median, q95: h.q95, name: 'h' }] : null; });
    const devAll = computed(() => p.value.deviation || null);
    function toMvt() {
      const s = settingsFromParams(P.res.result.params || {});
      Object.assign(s, { kind: 'mvtblf_plus', slack: false, deviation: false, title: '' });
      P.set = s; prime(P.defaults);
      goStep(4);
      toast('The settings of this model, with MvtBLF+ (classes of free shape), are in steps 1 to 4. Check them, then press Fit the model in step 5.', 'info', '', 6000);
    }
    return { p, ax, classes, fluo, options, cur, modeOf, picture, absItems, spectra, bfp, fname, use, hItems, devAll, toMvt, cavs, P, STATS, SLACK_LEVEL, SLACK_TITLE, ivl, ivlPct, num, FEASIBLE: FEASIBLE_WORDS };
  },
  template: `
  <div class="col gap-12" data-mblfplus-classes>
    <p class="fp-note">{{ p.model.words }}. Every picture is the <b>mean contribution</b> of the class to the samples (its shape times its mean score), in the units of the data; the bands and the 5 % / 95 % pictures are its 90 % credible interval.</p>
    <Callout v-if="use" :kind="use.empty && use.empty.length ? 'warning' : 'info'" data-mblfplus-use-words>{{ use.text }} The prior shrinks the size of a class the data do not need, so the number of classes chosen is only an upper limit. A class is flagged when the 5 % end of the interval of its share of the class sizes is below 1 %.</Callout>
    <div class="mblfplus-gallery">
      <button v-for="(c, i) in classes" :key="c.k" type="button" class="mblfplus-thumb" :class="{ on: i === P.view.cls, empty: c.empty }" :data-mblfplus-class="i" :data-empty="c.empty ? 1 : 0" @click="P.view.cls = i">
        <div class="row" style="gap:6px;align-items:center"><b class="small">{{ c.name }}</b><span v-if="c.empty" class="mblfplus-badge" data-mblfplus-empty>may be empty</span><span class="grow"></span><span v-if="c.share" class="muted xs">{{ ivlPct(c.share) }}</span><span v-else class="muted xs">absorbance only</span></div>
        <EEMView v-if="picture(c)" :ex="ax.ex" :em="ax.em" :z="picture(c)" compact :height="170" marginals="none" :units="ax.units" :caveats="cavs(p, c)"/>
        <div v-else class="mblfplus-dark muted xs">Seen in the absorbance only</div>
      </button>
    </div>
    <div class="card flat" :class="{ 'mblfplus-empty': cur.empty }" :data-mblfplus-class-detail="cur.name">
      <div class="card-head"><h3>{{ cur.name }}</h3><span v-if="cur.empty" class="mblfplus-badge">may be empty</span><span class="grow"></span><Seg v-if="classes.length > 1" v-model="P.view.cls" :options="options" small data-mblfplus-class-seg/></div>
      <div class="card-body col gap-12">
        <Callout v-if="cur.empty" kind="warning">The size of this class may be zero (its interval reaches zero). Its picture is then drawn from the prior: it says nothing about the samples. Fit with fewer classes, or report only the others.</Callout>
        <div class="fp-stats">
          <PlusStat v-if="cur.size_share" label="Share of the class sizes" :value="(100 * cur.size_share.median).toFixed(1) + ' %'" :sub="'90 % interval ' + (100 * cur.size_share.q05).toFixed(1) + ' to ' + (100 * cur.size_share.q95).toFixed(1) + ' %'" :level="cur.empty ? 'warning' : ''" help="The size of a class is the typical level of its scores; its share is taken among the classes of its kind (fluorescent or dark). An interval that reaches zero means the data may not need the class." data-mblfplus-size/>
          <PlusStat v-if="cur.share" label="Share of the fluorescence" :value="(100 * cur.share.median).toFixed(0) + ' %'" :sub="'90 % interval ' + (100 * cur.share.q05).toFixed(0) + ' to ' + (100 * cur.share.q95).toFixed(0) + ' %'" help="The share of the fluorescence signal, not of the organic matter: classes differ in how efficiently they fluoresce."/>
          <PlusStat label="Mean score" :value="num(cur.mean_score.median, 3)" :sub="'90 % interval ' + num(cur.mean_score.q05, 3) + ' to ' + num(cur.mean_score.q95, 3) + (cur.mean_score.units ? ' ' + cur.mean_score.units : '')"/>
          <PlusStat v-if="cur.yield" label="Apparent quantum yield" :value="num(cur.yield.median, 3)" :sub="'90 % interval ' + num(cur.yield.q05, 3) + ' to ' + num(cur.yield.q95, 3)" :help="'Fluorescence per unit of absorbance of the class, in ' + (cur.yield.units || 'the units of the data') + ' (converted back from the rescaled data the model is fitted to, so fits of the same instrument compare): comparable between classes and fits, not an absolute quantum yield.'"/>
          <PlusStat v-if="cur.slack_share" label="Departure from a product" :value="(100 * cur.slack_share.median).toFixed(1) + ' %'" :sub="'90 % interval ' + (100 * cur.slack_share.q05).toFixed(1) + ' to ' + (100 * cur.slack_share.q95).toFixed(1) + ' %'" help="The share of the light of the class that the slack moves: the class is emission times excitation times the exponential of a smooth surface (the slack), and this is how much of its light lies elsewhere than in the plain product of the two spectra (half the summed absolute difference of the two, both with unit volume). Near zero: the class is a product of two spectra."/>
          <PlusStat v-if="cur.sigma_r" label="Scale of the slack" :value="num(cur.sigma_r.median, 3)" :sub="'90 % interval ' + num(cur.sigma_r.q05, 3) + ' to ' + num(cur.sigma_r.q95, 3) + '; prior scale ' + num(cur.sigma_r.prior_scale, 3)" help="The posterior of the scale of the slack of this class, against the scale of its half-normal prior. Near zero: no departure from a product is needed." data-mblfplus-sigma-r/>
          <PlusStat v-if="cur.deviation" label="Size of h (root mean square)" :value="num(cur.deviation.rms.median, 3)" :sub="'90 % interval ' + num(cur.deviation.rms.q05, 3) + ' to ' + num(cur.deviation.rms.q95, 3)" help="How far the absorbance of the class departs from its excitation spectrum, on the log scale (0 = Kasha’s rule holds exactly; 0.1 is about 10 %)." data-mblfplus-h-size/>
        </div>
        <PlusVerdict v-if="cur.slack_verdict" :level="SLACK_LEVEL[cur.slack_verdict.level] || 'note'" :title="SLACK_TITLE[cur.slack_verdict.level]" :data-mblfplus-slack-verdict="cur.slack_verdict.level">{{ cur.slack_verdict.text }}
          <button v-if="cur.slack_verdict.level === 'group'" type="button" class="btn sm" style="margin-left:8px" data-mblfplus-to-mvt @click="toMvt"><Icon name="layer-group" size="15"/>Fit MvtBLF+ with these settings</button></PlusVerdict>
        <template v-if="modeOf(cur, 'fluorescence')">
          <div class="row wrap" style="align-items:center;gap:8px"><b class="small">Fluorescence</b><span class="grow"></span><Seg v-model="P.view.stat" :options="STATS" small data-mblfplus-stat/></div>
          <EEMView :ex="ax.ex" :em="ax.em" :z="picture(cur, P.view.stat)" :height="400" marginals="none" :units="ax.units" :export-name="fname(cur)" :caveats="cavs(p, cur)"/>
        </template>
        <div class="fp-two">
          <PlusBands v-if="spectra" :items="spectra" title="Emission and excitation spectra" help="The two spectra whose product is the class (BFP), with their 90 % bands. Their scale is a convention: only the shape matters." y-title="relative intensity" :export-caveats="cavs(p, cur)" :filename="fname(cur) + '-spectra'"/>
          <PlusBands v-if="absItems" :items="absItems" title="Absorbance of the class" help="The mean contribution of the class to the absorbance spectra, with its 90 % band." y-title="absorbance" :legend="false" :export-caveats="cavs(p, cur)" :filename="fname(cur) + '-absorbance'"/>
          <PlusBands v-if="hItems" :items="hItems" title="Deviation from Kasha’s rule (h)" help="The log of the ratio by which the absorbance of the class departs from its excitation spectrum at every wavelength, with its 90 % band. 0 = Kasha’s rule holds; a positive h means less absorbance than the excitation spectrum implies." y-title="h (log scale)" :legend="false" rangemode="normal" :export-caveats="cavs(p, cur)" :filename="fname(cur) + '-deviation'" data-mblfplus-deviation-chart/>
        </div>
        <p class="small muted" v-if="devAll">The scale of h, one for all classes: {{ num(devAll.sigma_h.median, 3) }} (90 % interval {{ num(devAll.sigma_h.q05, 3) }} to {{ num(devAll.sigma_h.q95, 3) }}), against a prior scale of {{ num(devAll.scale, 3) }}.</p>
        <p class="fp-note">{{ FEASIBLE }} A narrow band here does not show that the data alone fix this shape.</p>
      </div>
    </div>
    <div class="card flat" data-mblfplus-compare-card><div class="card-head"><h3>Compare with a PARAFAC result</h3></div>
      <div class="card-body"><PlusCompare :rid="P.resRid" :kind="(p.model || {}).kind || 'mvtblf_plus'"/></div></div>
  </div>`,
};

// ---------------------------------------------------------------- the samples not in the fit, scored against it (review item 15)
const TYPICAL = { inside: 'Inside', unusual: 'Unusual', outside: 'Outside', unknown: 'Not judged', unusable: 'Cannot be used' };
const TYPICAL_LEVEL = { inside: 'good', unusual: 'warning', outside: 'bad', unknown: 'note', unusable: 'bad' };
export const PlusLeftOut = {
  name: 'PlusLeftOut',
  components: { Icon, PlotlyChart, ChartCard, Callout },
  setup() {
    const p = computed(() => P.res.p);
    const ans = computed(() => loadProjection());
    const d = computed(() => (ans.value ? ans.value.data : null));
    const again = () => loadProjection(true);
    const M = computed(() => (d.value && d.value.ids.length ? { m: nd(d.value.mean), lo: nd(d.value.lower), hi: nd(d.value.upper) } : null));
    const rows = computed(() => {
      if (!M.value) return [];
      const K = M.value.m.shape[1], pv = arr(d.value.per_value), mis = arr(d.value.misfit), az = arr(d.value.abs_surprise);
      return d.value.ids.map((id, i) => ({ id, why: d.value.why[i], measured: d.value.measured[i], typical: d.value.typical[i], pv: pv[i], mis: mis[i], az: az[i], note: d.value.notes[i], lim: (d.value.limits || [])[i],
        sc: d.value.names.map((_, k) => ({ m: M.value.m.data[i * K + k], lo: M.value.lo.data[i * K + k], hi: M.value.hi.data[i * K + k] })) }));
    });
    // the training scores (grey) with the left-out samples on top, class 1 against class 2 (or against the sample when there is one class)
    const traces = computed(() => {
      themeState.version;
      if (!M.value) return [];
      const t = tokens(), sc = p.value.scores, tr = nd(sc.median), K = tr.shape[1], two = K > 1;
      const ltr = { x: two ? col(tr, 0) : sc.ids, y: col(tr, two ? 1 : 0), type: 'scatter', mode: 'markers', name: 'Samples of the fit', marker: { size: 6, color: withAlpha(t.text, 0.25) }, hovertemplate: '%{text}<extra>in the fit</extra>', text: sc.ids };
      const m = M.value.m, lo = M.value.lo, hi = M.value.hi, ys = col(m, two ? 1 : 0), xs = two ? col(m, 0) : d.value.ids;
      const err = (a, b) => a.map((v, i) => (v === null || b[i] === null ? null : Math.abs(v - b[i])));
      const lt = { x: xs, y: ys, type: 'scatter', mode: 'markers', name: 'Not in the fit', text: d.value.ids, hovertemplate: '%{text}<extra>not in the fit</extra>',
        marker: { size: 9, symbol: 'diamond', color: d.value.typical.map((w) => (w === 'outside' || w === 'unusable' ? t.danger || '#c0392b' : w === 'unusual' ? t.warning || '#d68910' : t.series[0])) },
        error_y: { type: 'data', symmetric: false, array: err(col(hi, two ? 1 : 0), ys), arrayminus: err(ys, col(lo, two ? 1 : 0)), thickness: 1, width: 2 },
        ...(two ? { error_x: { type: 'data', symmetric: false, array: err(col(hi, 0), xs), arrayminus: err(xs, col(lo, 0)), thickness: 1, width: 2 } } : {}) };
      return [ltr, lt];
    });
    const layout = computed(() => {
      const n = d.value ? d.value.names : [], two = n.length > 1;
      return { xaxis: { title: { text: two ? n[0] : 'Sample' }, rangemode: 'tozero', ...(two ? {} : { type: 'category' }) }, yaxis: { title: { text: two ? n[1] : n[0] }, rangemode: 'tozero' }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.3, yanchor: 'top' } };
    });
    const table = computed(() => (d.value ? { columns: ['Sample', 'Why not in the fit', 'Measured', 'How typical', 'Log density per value', 'Misfit of the EEM', ...d.value.names.flatMap((n) => [n, `${n} 5 %`, `${n} 95 %`])],
      rows: rows.value.map((r) => [r.id, r.why, r.measured, TYPICAL[r.typical] || r.typical, r.pv, r.mis, ...r.sc.flatMap((x) => [x.m, x.lo, x.hi])]) } : null));
    const cav = computed(() => [...cavs(p.value), { id: 'not-in-fit', text: 'These samples were not in the fit: they are scored against it as a saved model would score new samples.' }]);
    return { p, ans, d, again, rows, traces, layout, table, cav, TYPICAL, TYPICAL_LEVEL, num, pct };
  },
  template: `
  <div class="col gap-8" data-mblfplus-leftout>
    <h3 class="fp-h3">The samples that are not in this fit</h3>
    <p class="fp-note">The samples of the project the model was not fitted to (excluded, or left out because they lack the absorbance or a covariate), scored against it as a saved model scores new samples: their class scores with the 90 % interval from the score integral over the posterior of the fit, and how typical they are compared with the samples of the fit (inside: at least the 5 % point; unusual: between the 1 % and 5 % points; outside: below the 1 % point). A sample without an absorbance spectrum is scored from its EEM alone, with wider intervals.</p>
    <Callout kind="critical" v-if="ans && ans.error">{{ ans.error }}</Callout>
    <p class="muted small" v-else-if="!d">Scoring the samples that are not in the fit …</p>
    <template v-else>
      <Callout kind="info" v-if="!d.available" data-mblfplus-leftout-stale>{{ d.reason }}</Callout>
      <p class="muted small" v-else-if="!d.ids.length" data-mblfplus-leftout-none>Every sample of the project (apart from the blanks) is in this fit.</p>
      <template v-else>
        <ChartCard title="Where they lie among the samples of the fit" :data="traces" :table="table" filename="mblfplus-not-in-fit" :export-caveats="cav" flat help="Grey: the posterior means of the samples of the fit. Diamonds: the samples not in the fit, with their 90 % intervals; orange = unusual, red = outside or cannot be used."><PlotlyChart :data="traces" :layout="layout" :height="340"/></ChartCard>
        <div class="table-wrap" style="max-height:320px"><table class="table mblfplus-leftout" data-mblfplus-leftout-table>
          <thead><tr><th>Sample</th><th>Why not in the fit</th><th>Measured</th><th>How typical</th><th title="Log predictive density per measured value; the samples of the fit give the limits">Log density per value</th><th>Misfit of the EEM</th><th v-for="n in d.names" :key="n">{{ n }}</th></tr></thead>
          <tbody><tr v-for="r in rows" :key="r.id" :data-mblfplus-leftout-row="r.id" :title="r.note">
            <td>{{ r.id }}</td><td class="small">{{ r.why }}</td><td class="small">{{ r.measured }}</td>
            <td><span class="chip" :class="TYPICAL_LEVEL[r.typical]">{{ TYPICAL[r.typical] || r.typical }}</span><div class="xs muted" v-if="r.lim && r.lim.q01 !== null && r.lim.q01 !== undefined">1 % {{ num(r.lim.q01, 3) }}, 5 % {{ num(r.lim.q05, 3) }}{{ r.lim.held_out ? ' (held out)' : ' (in-sample)' }}</div></td>
            <td>{{ num(r.pv, 3) }}</td><td>{{ pct(r.mis, 1) }}</td>
            <td v-for="(x, k) in r.sc" :key="k">{{ num(x.m, 3) }}<div class="xs muted">{{ num(x.lo, 3) }} to {{ num(x.hi, 3) }}</div></td>
          </tr></tbody>
        </table></div>
        <p class="muted xs">Each sample is compared with the samples of the fit that have the same measurements (the 1 % and 5 % points are under How typical). With both measurements the limits come from the leave-one-out when the fit has it; otherwise, and for a sample with the EEM alone, they come from the samples of the fit in-sample, which are a little too good, so a left-out sample is called unusual or outside a little too often. Scores from {{ d.n_draws }} posterior draws with {{ d.n_importance }} importance draws each.</p>
        <div class="row"><button type="button" class="btn sm" data-mblfplus-leftout-again :disabled="ans.busy" @click="again"><Icon name="sync" size="15"/>Score them again</button></div>
      </template>
    </template>
  </div>`,
};

// ---------------------------------------------------------------- scores
const PlusScores = {
  name: 'PlusScores',
  components: { Icon, PlotlyChart, ChartCard, DataTable, Callout },
  setup() {
    const p = computed(() => P.res.p);
    const sc = computed(() => p.value.scores);
    const M = computed(() => ({ med: nd(sc.value.median), lo: nd(sc.value.q05), hi: nd(sc.value.q95) }));
    const groups = computed(() => {
      const names = sc.value.names, f = [], d = [];
      names.forEach((n, k) => (n.startsWith('Dark') ? d : f).push(k));
      return [{ id: 'f', ks: f, title: 'Scores of the fluorescent classes', y: `score (${axesOf(p.value).units || 'data units'})` }, { id: 'd', ks: d, title: 'Scores of the dark classes', y: 'score (absorbance)' }].filter((g) => g.ks.length);
    });
    const traces = (g) => {
      themeState.version;
      const t = tokens(), ids = sc.value.ids;
      return g.ks.map((k, j) => {
        const m = col(M.value.med, k), lo = col(M.value.lo, k), hi = col(M.value.hi, k);
        return { x: ids, y: m, type: 'scatter', mode: 'markers', name: sc.value.names[k], marker: { size: 7, color: t.series[k % t.series.length] },
          error_y: { type: 'data', symmetric: false, array: hi.map((v, i) => v - m[i]), arrayminus: m.map((v, i) => v - lo[i]), thickness: 1.2, width: 3, color: withAlpha(t.series[k % t.series.length], 0.7) },
          hovertemplate: `%{x}: %{y:.4g}<extra>${sc.value.names[k]}</extra>`, offsetgroup: j };
      });
    };
    const layout = (g) => ({ xaxis: { title: { text: 'Sample' }, type: 'category', tickangle: -45, automargin: true }, yaxis: { title: { text: g.y }, rangemode: 'tozero' }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.35 } });
    const columns = computed(() => [{ key: 'id', label: 'Sample' }, ...sc.value.names.map((n, k) => ({ key: `c${k}`, label: n, type: 'num', fmt: (v, r) => `${num(v, 3)} (${num(r[`lo${k}`], 3)} to ${num(r[`hi${k}`], 3)})` }))]);
    const rows = computed(() => sc.value.ids.map((id, i) => {
      const r = { id };
      sc.value.names.forEach((_, k) => { const K = M.value.med.shape[1]; r[`c${k}`] = M.value.med.data[i * K + k]; r[`lo${k}`] = M.value.lo.data[i * K + k]; r[`hi${k}`] = M.value.hi.data[i * K + k]; });
      return r;
    }));
    const vars = computed(() => sc.value.names.map((n, k) => (n.startsWith('Dark') ? `mblfplus_d${k - sc.value.names.filter((x) => !x.startsWith('Dark')).length + 1}` : `mblfplus_c${k + 1}`)));
    // the correlation between the classes (Corr): K x K mean, 90 % interval, P(> 0)
    const corr = computed(() => {
      const c = p.value.correlation;
      if (!c) return null;
      const m = nd(c.mean), lo = nd(c.q05), hi = nd(c.q95), pp = nd(c.prob_positive), K = m.shape[0];
      const at = (a, i, j) => a.data[i * K + j];
      return { names: c.names, K, cell: (i, j) => ({ mean: at(m, i, j), lo: at(lo, i, j), hi: at(hi, i, j), p: at(pp, i, j) }) };
    });
    const corrStyle = (v) => {
      themeState.version;
      const t = tokens(), a = Math.min(0.55, Math.abs(v) * 0.6);
      return { background: withAlpha(v >= 0 ? t.series[0] : t.series[3 % t.series.length], a) };
    };
    const corrTable = computed(() => {
      const c = corr.value;
      if (!c) return null;
      const rows = [];
      for (let i = 0; i < c.K; i++) for (let j = i + 1; j < c.K; j++) { const x = c.cell(i, j); rows.push([c.names[i], c.names[j], x.mean, x.lo, x.hi, x.p]); }
      return { columns: ['class', 'with class', 'correlation (mean)', '5 %', '95 %', 'P(> 0)'], rows };
    });
    const high = computed(() => {
      const c = corr.value, out = [];
      if (!c) return out;
      for (let i = 0; i < c.K; i++) for (let j = i + 1; j < c.K; j++) { const x = c.cell(i, j); if (x.lo > 0.8) out.push(`${c.names[i]} and ${c.names[j]}`); }
      return out;
    });
    const toLeftOut = () => { P.tab7 = 'leftout'; goStep(7); };
    return { p, sc, groups, traces, layout, columns, rows, vars, exportScores, plural, corr, corrStyle, corrTable, high, num, pct, cavs, toLeftOut };
  },
  template: `
  <div class="col gap-12" data-mblfplus-scores>
    <p class="fp-note">The score of a class in a sample is its mean intensity over the EEM (dark classes: over the absorbance spectrum), with its 90 % credible interval. The scores are non-negative. They are published as variables ({{ vars.join(', ') }}, each with its uncertainty as <i>_sd</i>, <i>mblfplus_misfit</i><template v-if="p.loo && !p.loo.error">, and how typical each sample is held out, <i>mblfplus_loo</i> with its <i>mblfplus_pareto_k</i></template>), so they can be plotted, clustered or used as covariates elsewhere.</p>
    <ChartCard v-for="g in groups" :key="g.id" :title="g.title" :data="traces(g)" flat :filename="'mblfplus-scores-' + g.id" :export-caveats="cavs(p)"><PlotlyChart :data="traces(g)" :layout="layout(g)" :height="360"/></ChartCard>
    <div class="row wrap"><b class="small">{{ plural(sc.ids.length, 'sample') }}</b><span class="grow"></span><button type="button" class="btn sm" data-mblfplus-export @click="exportScores"><Icon name="download-alt" size="15"/>Download the scores (CSV)</button></div>
    <DataTable :columns="columns" :rows="rows" max-height="420px" data-mblfplus-scores-table/>
    <template v-if="corr && corr.K > 1">
      <h3 class="fp-h3">Do the classes come and go together?</h3>
      <p class="fp-note">The correlation between the log-scores of every two classes, beyond what the covariates explain: its posterior mean, its 90 % credible interval and the probability that it is above zero. Two classes whose correlation is near +1 are often one material split in two; a negative one means that one tends to replace the other.</p>
      <ChartCard title="Correlation between the classes" :table="corrTable" filename="mblfplus-correlation" :export-caveats="cavs(p)" flat>
        <div class="table-wrap"><table class="table mblfplus-corr" data-mblfplus-corr>
          <thead><tr><th></th><th v-for="n in corr.names" :key="n">{{ n }}</th></tr></thead>
          <tbody><tr v-for="(a, i) in corr.names" :key="a"><th>{{ a }}</th>
            <td v-for="(b, j) in corr.names" :key="b" :style="i !== j ? corrStyle(corr.cell(i, j).mean) : null" :data-mblfplus-corr-cell="i + '-' + j">
              <template v-if="i === j"><span class="muted">1</span></template>
              <template v-else><b>{{ num(corr.cell(i, j).mean, 2) }}</b><div class="xs">{{ num(corr.cell(i, j).lo, 2) }} to {{ num(corr.cell(i, j).hi, 2) }}</div><div class="xs muted">P(&gt; 0) {{ pct(corr.cell(i, j).p, 0) }}</div></template>
            </td></tr></tbody>
        </table></div>
      </ChartCard>
      <Callout v-if="high.length" kind="warning" data-mblfplus-corr-high>The scores of {{ high.join('; ') }} rise and fall together (the 5 % end of the interval is above 0.8): they may be one material split in two. Try one class fewer.</Callout>
    </template>
    <p class="fp-note" data-mblfplus-leftout-link>The samples of the project that are not in this fit (excluded, or left out for lacking the absorbance or a covariate) are scored against it in step 7. <button type="button" class="btn sm quiet" @click="toLeftOut">Score them (step 7)</button></p>
  </div>`,
};

// ---------------------------------------------------------------- covariates
const ratioTxt = (x) => (x === null || x === undefined || !Number.isFinite(x) ? '–' : x >= 100 || x < 0.01 ? x.toExponential(1) : x.toFixed(x >= 10 ? 1 : 2));
const SETS = { prior: 'the prior', data: 'the data', both: 'both', unknown: '–' };
const SETS_TITLE = {
  prior: 'The feasible range reaches clearly beyond the credible interval, and the interval does not reach beyond the range: inside the range the prior decides.',
  data: 'The credible interval reaches beyond the whole feasible range on both sides: the uncertainty of the data is larger than what they cannot decide.',
  both: 'The interval reaches beyond the feasible range on one side and the range beyond the interval on the other (or they are not clearly apart): both the data and the prior shape it.',
  unknown: 'A number is missing.',
};
const PlusCovariates = {
  name: 'PlusCovariates',
  components: { Icon, PlotlyChart, ChartCard, Callout, PlusCategoryEffects },
  setup() {
    const p = computed(() => P.res.p);
    const covs = computed(() => p.value.covariates);
    const fin = (x) => x !== null && x !== undefined && Number.isFinite(x) && x > 0;
    // what sets the interval: the server's comparison of intervals (1.1.0); an older result has only the medians of the bounds
    const sets = (r) => r.sets || (fin(r.feasible_low) && fin(r.feasible_high) && fin(r.ratio.q05) && fin(r.ratio.q95) && Math.log(r.ratio.q95 / r.ratio.q05) < Math.log(r.feasible_high / r.feasible_low) - 1e-9 ? 'prior' : 'data');
    const bandTxt = (b, med) => (b ? `${ratioTxt(b.median)} (${ratioTxt(b.q05)} to ${ratioTxt(b.q95)})` : ratioTxt(med));
    const traces = (c) => {
      themeState.version;
      const t = tokens(), names = c.classes.map((r) => r.name);
      const feas = c.classes.map((r) => (fin(r.feasible_low) && fin(r.feasible_high) ? [r.feasible_low, r.feasible_high] : null));
      const outer = c.classes.map((r) => { const lo = r.feasible_low_band, hi = r.feasible_high_band; return lo && hi && fin(lo.q05) && fin(hi.q95) ? [lo.q05, hi.q95] : null; });
      const out = [];
      if (outer.some(Boolean)) {
        out.push({ x: outer.map((f) => (f ? f[1] - f[0] : null)), base: outer.map((f) => (f ? f[0] : null)), y: names, type: 'bar', orientation: 'h', name: 'Feasible range with the spread of its bounds',
          marker: { color: withAlpha(t.text3 || '#888888', 0.12), line: { width: 0 } }, width: 0.62, hovertemplate: '%{y}: from %{base:.3g} (5 % end of the lower bound)<extra></extra>' });
      }
      out.push({ x: feas.map((f) => (f ? f[1] - f[0] : null)), base: feas.map((f) => (f ? f[0] : null)), y: names, type: 'bar', orientation: 'h', name: 'Feasible range (medians of its bounds)',
        marker: { color: withAlpha(t.text3 || '#888888', 0.3), line: { width: 0 } }, width: 0.45, hovertemplate: '%{y}: feasible from %{base:.3g}<extra></extra>' });
      out.push({ x: c.classes.map((r) => r.ratio.median), y: names, type: 'scatter', mode: 'markers', name: 'Posterior median, 90 % interval', marker: { size: 10, color: t.series[0] },
        error_x: { type: 'data', symmetric: false, array: c.classes.map((r) => r.ratio.q95 - r.ratio.median), arrayminus: c.classes.map((r) => r.ratio.median - r.ratio.q05), thickness: 2, width: 6, color: t.series[0] },
        hovertemplate: '%{y}: ratio %{x:.3g}<extra></extra>' });
      return out;
    };
    const layout = (c) => ({ barmode: 'overlay', xaxis: { type: 'log', title: { text: `Ratio of the scores, ${c.label} at ${num(c.to, 3)} against ${num(c.from, 3)}` } }, yaxis: { autorange: 'reversed', automargin: true },
      shapes: [{ type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: tokens().text3, width: 1, dash: 'dot' } }], margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.35 } });
    const perUnit = (c, k) => { const u = c.per_unit[k]; return u ? `${(100 * u.median).toFixed(1)} % (${(100 * u.q05).toFixed(1)} to ${(100 * u.q95).toFixed(1)} %)` : '–'; };
    const caveatsOf = () => cavs(p.value).filter((x) => x.id !== 'component-size');
    return { p, covs, sets, bandTxt, traces, layout, perUnit, ratioTxt, num, pct, SETS, SETS_TITLE, caveatsOf, exportFile };
  },
  template: `
  <div class="col gap-12" data-mblfplus-covariates>
    <p class="fp-note">How each class changes with a covariate: the ratio of its scores between the 10th and the 90th percentile of the covariate (the other covariates at their mean), with its 90 % credible interval. 1 = no change. The grey bar is the <b>feasible range</b>: the ratios the data alone cannot tell apart (nothing negative beyond the measurement error), with the medians of its two bounds over the posterior draws; the paler bar adds the spread of the bounds (from the 5 % end of the lower bound to the 95 % end of the upper). The last column compares the credible interval with the feasible range, interval with interval.</p>
    <div class="card flat" v-for="c in covs" :key="c.key" :data-mblfplus-cov-card="c.key">
      <template v-if="c.kind === 'category'"><div class="card-head"><h3>{{ c.label }}</h3><span class="muted small">a category, against {{ c.against }}</span></div>
        <div class="card-body"><PlusCategoryEffects :cov="c"/></div></template>
      <template v-else>
      <div class="card-head"><h3>{{ c.label }}</h3><span class="muted small">from {{ num(c.from, 3) }} to {{ num(c.to, 3) }} (10th to 90th percentile)</span></div>
      <div class="card-body col gap-8">
        <ChartCard :title="'Ratio of the scores per class: ' + c.label" :data="traces(c)" :export-caveats="caveatsOf()" :filename="'mblfplus-covariate-' + c.label" flat><PlotlyChart :data="traces(c)" :layout="layout(c)" :height="170 + 44 * c.classes.length"/></ChartCard>
        <div class="table-wrap"><table class="table" data-mblfplus-cov-table>
          <thead><tr><th>Class</th><th>Ratio (90 % interval)</th><th>Feasible range (each bound with its 90 % interval)</th><th>P(increase)</th><th>Change per unit</th><th>What sets the interval</th></tr></thead>
          <tbody><tr v-for="r in c.classes" :key="r.k">
            <td>{{ r.name }}</td><td>{{ ratioTxt(r.ratio.median) }} ({{ ratioTxt(r.ratio.q05) }} to {{ ratioTxt(r.ratio.q95) }})</td>
            <td class="wrap" data-mblfplus-feasible>{{ bandTxt(r.feasible_low_band, r.feasible_low) }} to {{ bandTxt(r.feasible_high_band, r.feasible_high) }}</td><td>{{ pct(r.prob_up, 0) }}</td><td>{{ perUnit(c, r.k) }}</td>
            <td :class="sets(r) === 'prior' ? 'warn' : ''" :data-mblfplus-prior-set="sets(r)" :title="SETS_TITLE[sets(r)]">{{ SETS[sets(r)] }}</td></tr></tbody>
        </table></div>
      </div>
      </template>
    </div>
    <div class="row"><button type="button" class="btn sm" data-mblfplus-export-covariates @click="exportFile('covariates', 'csv')"><Icon name="download-alt" size="15"/>Download the covariate effects (CSV)</button></div>
    <Callout kind="info">An effect is the change associated with the covariate in these samples; it is not a cause. A ratio says how the score of a class changes, not how much of a substance there is: a class’s score is its fluorescence signal.</Callout>
  </div>`,
};

// ---------------------------------------------------------------- measurement error
const PARAMS = [{ key: 'floor', label: 'Floor', words: 'the error of a measurement near zero signal' }, { key: 'cv', label: 'Coefficient of variation', words: 'the error in proportion to the signal, above the knee' },
  { key: 'sharpness', label: 'Sharpness', words: 'how abruptly the floor gives way to the proportional part' }];
const PlusNoise = {
  name: 'PlusNoise',
  components: { PlotlyChart, ChartCard, PlusStat },
  setup() {
    const p = computed(() => P.res.p);
    const rows = computed(() => p.value.noise);
    const priorRange = (o) => (o && o.prior_median ? [o.prior_median * Math.exp(-1.645 * o.prior_sd_log), o.prior_median * Math.exp(1.645 * o.prior_sd_log)] : null);
    const curve = (n) => {
      themeState.version;
      const t = tokens(), c = n.curve, x = arr(c.signal), out = [];
      out.push({ x, y: arr(c.q95), type: 'scatter', mode: 'lines', line: { width: 0, color: t.series[0] }, hoverinfo: 'skip', showlegend: false });
      out.push({ x, y: arr(c.q05), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: withAlpha(t.series[0], 0.22), name: '90 % band', hoverinfo: 'skip' });
      out.push({ x, y: arr(c.median), type: 'scatter', mode: 'lines', line: { width: 2, color: t.series[0] }, name: 'Posterior median' });
      return out;
    };
    const curveLayout = (n) => ({ xaxis: { title: { text: `Signal (${unitOf(n)})` }, rangemode: 'tozero' }, yaxis: { title: { text: `SD of the error (${unitOf(n)})` }, rangemode: 'tozero' }, margin: { t: 10, r: 10 },
      showlegend: true, legend: { orientation: 'h', y: -0.32, yanchor: 'top' }, shapes: n.knee ? [{ type: 'line', x0: n.knee, x1: n.knee, yref: 'paper', y0: 0, y1: 1, line: { color: tokens().text3, width: 1, dash: 'dot' } }] : [],
    });
    const unitOf = (n) => (n.name === 'absorbance' ? 'absorbance' : axesOf(p.value).units || 'data units');
    const vsPrior = (n) => {
      themeState.version;
      const t = tokens(), ps = PARAMS.filter((q) => n[q.key] && n[q.key].prior_median);
      const pr = ps.map((q) => priorRange(n[q.key]));
      const post = ps.map((q) => n[q.key]);
      const rel = (o, v) => v / o.prior_median;
      return [
        { x: ps.map(() => 1), y: ps.map((q) => q.label), type: 'scatter', mode: 'markers', name: 'Prior: median and 90 % range', marker: { size: 9, symbol: 'line-ns-open', color: t.text3 },
          error_x: { type: 'data', symmetric: false, array: pr.map((r, i) => r[1] / post[i].prior_median - 1), arrayminus: pr.map((r, i) => 1 - r[0] / post[i].prior_median), thickness: 6, width: 0, color: withAlpha(t.text3 || '#888888', 0.45) } },
        { x: post.map((o) => rel(o, o.median)), y: ps.map((q) => q.label), type: 'scatter', mode: 'markers', name: 'Posterior: median and 90 % interval', marker: { size: 10, color: t.series[0] },
          error_x: { type: 'data', symmetric: false, array: post.map((o) => rel(o, o.q95) - rel(o, o.median)), arrayminus: post.map((o) => rel(o, o.median) - rel(o, o.q05)), thickness: 2, width: 6, color: t.series[0] } },
      ];
    };
    const vsLayout = { xaxis: { type: 'log', title: { text: 'Relative to the prior median' } }, yaxis: { autorange: 'reversed', automargin: true }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.45 } };
    return { p, rows, PARAMS, priorRange, curve, curveLayout, vsPrior, vsLayout, unitOf, MODE_NICE, num, ivl, cavs };
  },
  template: `
  <div class="col gap-12" data-mblfplus-noise>
    <p class="fp-note" v-if="p.model.noise === 'smooth_max'">The measurement error of each measurement has a <b>floor</b> at low signal and grows in <b>proportion</b> to the signal above a <b>knee</b> (floor divided by the coefficient of variation); the <b>sharpness</b> says how abruptly one gives way to the other. Its three numbers are learned from the data; their priors come from measured instrument noise. A posterior far from its prior says the data disagree with that noise; one on top of it says the data had little to add.</p>
    <p class="fp-note" v-else>The measurement error is the same at every signal level; its size is learned from the data.</p>
    <div class="card flat" v-for="n in rows" :key="n.name" :data-mblfplus-noise-mode="n.name">
      <div class="card-head"><h3>{{ MODE_NICE[n.name] || n.name }}</h3></div>
      <div class="card-body col gap-12">
        <template v-if="n.model === 'constant'">
          <div class="fp-stats"><PlusStat label="Standard deviation of the error" :value="num(n.sd.median, 3)" :sub="'90 % interval ' + num(n.sd.q05, 3) + ' to ' + num(n.sd.q95, 3) + ' ' + unitOf(n)"/></div>
        </template>
        <template v-else>
          <div class="table-wrap"><table class="table" data-mblfplus-noise-table>
            <thead><tr><th>Parameter</th><th>Posterior median (90 % interval)</th><th>Prior median (90 % range)</th><th>What it is</th></tr></thead>
            <tbody><tr v-for="q in PARAMS" :key="q.key" v-show="n[q.key]">
              <td>{{ q.label }}</td><td>{{ ivl(n[q.key], 3) }}</td><td>{{ num(n[q.key].prior_median, 3) }} ({{ priorRange(n[q.key]).map((x) => num(x, 3)).join(' to ') }})</td><td class="small">{{ q.words }}</td></tr>
              <tr v-if="n.knee"><td>Knee</td><td>{{ num(n.knee, 3) }}</td><td>–</td><td class="small">the signal ({{ unitOf(n) }}) above which the proportional part dominates</td></tr></tbody>
          </table></div>
          <div class="fp-two">
            <ChartCard title="The posterior against the prior" help="Each parameter divided by its prior median (log axis): the grey bar is the 90 % range of the prior, the dot and whiskers the posterior." :data="vsPrior(n)" :export-caveats="cavs(p)" :filename="'mblfplus-noise-prior-' + n.name" flat><PlotlyChart :data="vsPrior(n)" :layout="vsLayout" :height="290"/></ChartCard>
            <ChartCard title="The error as a function of the signal" help="The standard deviation of the measurement error at each signal level, with its 90 % band; the dotted line is the knee." :data="curve(n)" :export-caveats="cavs(p)" :filename="'mblfplus-noise-' + n.name" flat><PlotlyChart :data="curve(n)" :layout="curveLayout(n)" :height="290"/></ChartCard>
          </div>
        </template>
        <ChartCard v-if="n.model === 'constant'" title="The error as a function of the signal" :data="curve(n)" :export-caveats="cavs(p)" :filename="'mblfplus-noise-' + n.name" flat><PlotlyChart :data="curve(n)" :layout="curveLayout(n)" :height="290"/></ChartCard>
      </div>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- samples
const VIEWS = [{ value: 'data', label: 'Data' }, { value: 'fitted', label: 'Fitted' }, { value: 'residual', label: 'Residual' }];
const PlusSamples = {
  name: 'PlusSamples',
  components: { Icon, Seg, Callout, EEMView, DataTable, PlotlyChart, ChartCard },
  setup() {
    const p = computed(() => P.res.p);
    const ax = computed(() => axesOf(p.value));
    const sc = computed(() => p.value.scores);
    const mis = computed(() => Object.fromEntries(Object.entries(p.value.misfit || {}).map(([k, v]) => [k, arr(v)])));
    const misKeys = computed(() => Object.keys(mis.value));
    const loo = computed(() => (p.value.loo && !p.value.loo.error ? { pv: arr(p.value.loo.per_value), k: arr(p.value.loo.pareto_k), pw: arr(p.value.loo.pointwise) } : null));
    const absZ = computed(() => (p.value.abs_check ? arr(p.value.abs_check.z) : null));
    const columns = computed(() => [{ key: 'id', label: 'Sample' },
      ...(loo.value ? [{ key: 'loo', label: 'Held-out log density per value', type: 'num', fmt: (v) => num(v, 3), title: 'The leave-one-out log predictive density of the sample, per measured value: low = the model finds the sample surprising' },
        { key: 'k', label: 'Pareto k', type: 'num', fmt: (v) => num(v, 2), title: 'Above 0.7 the model changes noticeably without the sample, and its held-out density is rough' }] : []),
      ...misKeys.value.map((k) => ({ key: `m_${k}`, label: `Misfit, ${k}`, type: 'num', fmt: (v) => pct(v, 1), title: 'Root mean square of the data minus the classes, relative to that of the data (0 = described exactly)' })),
      ...(absZ.value ? [{ key: 'az', label: 'Absorbance against the EEM', type: 'num', fmt: (v) => num(v, 2), title: 'Root mean square z of the measured absorbance against the absorbance predicted from the EEM alone: about 1 = they agree; much larger can point to an inner-filter problem or a non-fluorescent absorber (in-sample)' }] : []),
      ...sc.value.names.map((n, k) => ({ key: `c${k}`, label: n, type: 'num', fmt: (v) => num(v, 3) }))]);
    const rows = computed(() => {
      const med = nd(sc.value.median), K = med.shape[1];
      return sc.value.ids.map((id, i) => {
        const r = { id };
        if (loo.value) { r.loo = loo.value.pv[i]; r.k = loo.value.k[i]; }
        for (const k of misKeys.value) r[`m_${k}`] = mis.value[k][i];
        if (absZ.value) r.az = absZ.value[i];
        sc.value.names.forEach((_, k) => { r[`c${k}`] = med.data[i * K + k]; });
        return r;
      });
    });
    if (!P.view.sample || !sc.value.ids.includes(P.view.sample)) P.view.sample = sc.value.ids[0];
    const ans = computed(() => loadSample(P.view.sample));
    const d = computed(() => (ans.value ? ans.value.data : null));
    const fl = computed(() => (d.value ? d.value.modes.find((m) => m.name === 'fluorescence') : null));
    const ab = computed(() => (d.value ? d.value.modes.find((m) => m.name === 'absorbance') : null));
    const view = computed({ get: () => (['data', 'fitted', 'residual'].includes(P.view.part) ? P.view.part : 'fitted'), set: (v) => { P.view.part = v; } });
    const absTraces = computed(() => {
      themeState.version;
      if (!ab.value) return [];
      const t = tokens(), x = Array.from(ax.value.wl);
      const out = [{ x, y: arr(ab.value.data), type: 'scatter', mode: 'markers', name: 'Measured', marker: { size: 5, color: t.text } },
        { x, y: arr(ab.value.fitted), type: 'scatter', mode: 'lines', name: 'Fitted (sum of the classes)', line: { width: 2.5, color: t.series[0] } }];
      ab.value.parts.forEach((pt, k) => out.push({ x, y: arr(pt), type: 'scatter', mode: 'lines', name: d.value.names[k], line: { width: 1.3, dash: 'dash', color: t.series[(k + 1) % t.series.length] } }));
      return out;
    });
    const absLayout = { xaxis: { title: { text: 'Wavelength (nm)' } }, yaxis: { title: { text: 'absorbance' } }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.32, yanchor: 'top' } };
    const partsShown = computed(() => (fl.value ? fl.value.parts.map((pt, k) => ({ k, name: d.value.names[k], z: img(pt) })).filter((x) => !d.value.names[x.k].startsWith('Dark')) : []));
    const rowClass = (r) => (r.id === P.view.sample ? 'on' : '');
    const pick = (r) => { P.view.sample = r.id; };
    const inSample = { id: 'in-sample', text: 'The fitted values and the residual are in-sample: the sample was fitted.' };
    const sCavs = computed(() => [...cavs(p.value), inSample]);
    // the samples the model finds most surprising: lowest held-out density per value first (or, without the leave-one-out, the largest misfit of the EEM first)
    const surprising = computed(() => {
      const ids = sc.value.ids;
      if (loo.value) {
        const o = ids.map((id, i) => ({ id, v: loo.value.pv[i], k: loo.value.k[i], elpd: loo.value.pw[i] })).filter((x) => Number.isFinite(x.v)).sort((a, b) => a.v - b.v);
        return { by: 'loo', rows: o.slice(0, 10) };
      }
      const m = misKeys.value.length ? mis.value[misKeys.value[0]] : [];
      return { by: 'misfit', rows: ids.map((id, i) => ({ id, v: m[i] })).filter((x) => Number.isFinite(x.v)).sort((a, b) => b.v - a.v).slice(0, 10) };
    });
    const surpriseTable = computed(() => (surprising.value.by === 'loo'
      ? { columns: ['Sample', 'Held-out log density per value', 'elpd of the sample', 'Pareto k'], rows: surprising.value.rows.map((x) => [x.id, x.v, x.elpd, x.k]) }
      : { columns: ['Sample', 'Misfit of the EEM (relative, in-sample)'], rows: surprising.value.rows.map((x) => [x.id, x.v]) }));
    const looCavs = computed(() => [...cavs(p.value), { id: 'relative-outlier', text: 'A surprising sample is unusual among these samples, not wrong: check it before excluding it.' },
      ...(surprising.value.by === 'misfit' ? [inSample] : [])]);
    const nBad = computed(() => (p.value.loo && !p.value.loo.error ? p.value.loo.n_bad : 0));
    const toPredict = (target) => { P.pred.sample = P.view.sample; P.pred.target = target; P.tab7 = 'one'; goStep(7); };
    return { p, ax, columns, rows, ans, d, fl, ab, view, VIEWS, absTraces, absLayout, toPredict, partsShown, rowClass, pick, img, P, pct, num, sCavs, loo, surprising, surpriseTable, looCavs, nBad };
  },
  template: `
  <div class="col gap-12" data-mblfplus-samples>
    <p class="fp-note">Every sample the model was fitted to<template v-if="loo">, with how typical it is when it is left out (its held-out log density per measured value: lower = more surprising) and its Pareto k</template>, its misfit (how much of the data the classes leave over, relative to the data; in-sample) and the median score of each class. Click a row to see the sample: its data, what the classes make of it, the residual and each class’s part.</p>
    <ChartCard :title="surprising.by === 'loo' ? 'The samples the model finds most surprising first' : 'The samples the classes describe worst first'" :help="surprising.by === 'loo' ? 'The ten samples with the lowest leave-one-out log predictive density per measured value (each sample held out whole). A Pareto k above 0.7 means the model changes noticeably without the sample: it is influential, and its held-out number is rough.' : 'The leave-one-out was not computed for this model, so the samples are ranked by the misfit of their EEM, which is in-sample (the sample was fitted). Fit with Compute the leave-one-out switched on for a held-out ranking.'" :table="surpriseTable" filename="mblfplus-surprising-samples" :export-caveats="looCavs" flat data-mblfplus-surprising :data-by="surprising.by">
      <div class="table-wrap" style="max-height:300px"><table class="table">
        <thead><tr><th v-for="c in surpriseTable.columns" :key="c">{{ c }}</th></tr></thead>
        <tbody><tr v-for="x in surprising.rows" :key="x.id" :class="{ on: x.id === P.view.sample }" style="cursor:pointer" :data-mblfplus-surprise-row="x.id" @click="P.view.sample = x.id">
          <td>{{ x.id }}</td><template v-if="surprising.by === 'loo'"><td>{{ num(x.v, 3) }}</td><td>{{ num(x.elpd, 4) }}</td><td :class="{ bad: x.k > 0.7 }">{{ num(x.k, 2) }}</td></template><td v-else>{{ pct(x.v, 1) }}</td></tr></tbody>
      </table></div>
    </ChartCard>
    <Callout v-if="loo && nBad" kind="warning" data-mblfplus-pareto-warning>{{ p.loo.text }}</Callout>
    <DataTable :columns="columns" :rows="rows" max-height="300px" :row-class="rowClass" @row-click="pick" :default-sort="null" data-mblfplus-samples-table/>
    <Callout kind="critical" v-if="ans && ans.error">{{ ans.error }}</Callout>
    <p class="muted small" v-else-if="!d">Reading the sample …</p>
    <div class="card flat" v-if="d" :data-mblfplus-sample="d.id">
      <div class="card-head"><h3>Sample {{ d.id }}</h3><span class="muted small" v-for="m in d.modes" :key="m.name">misfit of the {{ m.name }}: {{ pct(m.misfit, 1) }}</span></div>
      <div class="card-body col gap-12">
        <p class="small">Scores: <span v-for="(n, k) in d.names" :key="n" class="mblfplus-score">{{ n }} {{ num(d.scores.median[k], 3) }} ({{ num(d.scores.q05[k], 3) }} to {{ num(d.scores.q95[k], 3) }})</span></p>
        <template v-if="fl">
          <div class="row wrap" style="align-items:center;gap:8px"><b class="small">Fluorescence</b><span class="grow"></span><Seg v-model="view" :options="VIEWS" small data-mblfplus-sample-view/></div>
          <EEMView :ex="ax.ex" :em="ax.em" :z="img(fl[view])" :kind="view === 'residual' ? 'diverging' : 'sequential'" :height="380" marginals="none" :units="ax.units" :export-name="'mblfplus-' + d.id + '-' + view" :caveats="sCavs"/>
          <b class="small">Each class’s part of this sample</b>
          <div class="mblfplus-parts">
            <div v-for="x in partsShown" :key="x.k" :data-mblfplus-part="x.k"><div class="xs"><b>{{ x.name }}</b></div><EEMView :ex="ax.ex" :em="ax.em" :z="x.z" compact :height="190" marginals="none" :units="ax.units" :caveats="sCavs"/></div>
          </div>
        </template>
        <template v-if="ab">
          <b class="small">Absorbance</b>
          <ChartCard title="Absorbance: measured, fitted and each class’s part" :data="absTraces" :export-caveats="sCavs" :filename="'mblfplus-' + d.id + '-absorbance'" flat><PlotlyChart :data="absTraces" :layout="absLayout" :height="300"/></ChartCard>
          <div class="row wrap"><button type="button" class="btn sm" data-mblfplus-to-predict @click="toPredict('absorbance')"><Icon name="arrow-right" size="15"/>Predict the absorbance of this sample from its EEM (step 7)</button></div>
        </template>
      </div>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- step 6: the tabs
export const PlusStepResults = {
  name: 'PlusStepResults',
  components: { Icon, Tabs, Callout, FpcaFrame, PlusGate, PlusStaleNote, PlusClasses, PlusScores, PlusCovariates, PlusNoise, PlusSamples, PlusVerdict },
  setup() {
    const res = computed(() => P.res);
    const p = computed(() => (P.res && P.resRid === P.rid ? P.res.p : null));
    const tabs = computed(() => {
      if (!p.value) return [];
      return [{ id: 'classes', label: 'Classes', icon: 'layer-group' }, { id: 'scores', label: 'Scores', icon: 'chart-line' },
        ...(p.value.covariates.length ? [{ id: 'covariates', label: 'Covariates', icon: 'sliders-v-alt' }] : []),
        { id: 'noise', label: 'Measurement error', icon: 'analysis' }, { id: 'samples', label: 'Samples', icon: 'table', dot: !!(p.value.loo && p.value.loo.n_bad) }];
    });
    watch(tabs, (t) => { if (t.length && !t.some((x) => x.id === P.tab)) P.tab = 'classes'; }, { immediate: true });
    const toChecks = () => { P.tab8 = 'convergence'; goStep(8); };
    return { P, res, p, tabs, levelOf, toChecks };
  },
  template: `
  <FpcaFrame :n="6">
    <PlusGate/>
    <div class="col gap-12" v-if="p" data-mblfplus-results>
      <PlusStaleNote/>
      <PlusVerdict v-if="p.diagnostics.verdict.level !== 'ok'" :level="levelOf(p.diagnostics.verdict.level)" title="Convergence." data-mblfplus-conv-note>{{ p.diagnostics.verdict.text }} <button type="button" class="btn sm quiet" @click="toChecks">See the checks (step 8)</button></PlusVerdict>
      <Tabs v-model="P.tab" :tabs="tabs" data-mblfplus-tabs/>
      <PlusClasses v-if="P.tab === 'classes'"/>
      <PlusScores v-else-if="P.tab === 'scores'"/>
      <PlusCovariates v-else-if="P.tab === 'covariates'"/>
      <PlusNoise v-else-if="P.tab === 'noise'"/>
      <PlusSamples v-else-if="P.tab === 'samples'"/>
      <div class="card flat mblfplus-caveats" data-mblfplus-caveats>
        <div class="card-head"><h3><Icon name="info-circle" size="16"/> What this cannot tell you</h3></div>
        <div class="card-body"><ul class="fp-list small"><li v-for="c in p.caveats" :key="c.id" :data-caveat="c.id">{{ c.text }}</li></ul></div>
      </div>
    </div>
  </FpcaFrame>`,
};
