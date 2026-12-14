// The lower half of the page Non-negative latent classes: a fitted model in six tabs (Classes, Scores, Covariates, Measurement error, Samples, Checks) and the box
// "What this cannot tell you".
import { computed, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Callout, Tabs, Seg } from '/static/js/components/Common.js';
import { EEMView } from '/static/js/components/EEMView.js';
import { DataTable } from '/static/js/components/DataTable.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { fmtDuration } from '/static/js/util.js';
import { P, jobs } from './PlusState.js';
import { loadSample, exportScores } from './PlusActions.js';
import { PlusStat, PlusVerdict, PlusSection, PlusBands, PlusInterval, nd, col, img, arr, axesOf, num, ivl, ivlPct, pct, nTxt, plural, levelOf } from './PlusCommon.js';

const MODE_NICE = { fluorescence: 'Fluorescence (EEM)', absorbance: 'Absorbance' };
const FEASIBLE_WORDS = 'A non-negative factorisation is not unique: a range of class shapes and scores (the feasible set) describes the data equally well, and inside it the prior decides.';

// ---------------------------------------------------------------- classes
const STATS = [{ value: 'q05', label: '5 %', title: 'The lower end of the 90 % interval at every point' }, { value: 'median', label: 'Median', title: 'The posterior median at every point' },
  { value: 'q95', label: '95 %', title: 'The upper end of the 90 % interval at every point' }];

const PlusClasses = {
  name: 'PlusClasses',
  components: { Seg, Callout, EEMView, PlusBands, PlusInterval, PlusStat, PlusSection },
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
    return { p, ax, classes, fluo, options, cur, modeOf, picture, absItems, spectra, bfp, fname, P, STATS, ivl, ivlPct, num, FEASIBLE: FEASIBLE_WORDS };
  },
  template: `
  <div class="col gap-12" data-mblfplus-classes>
    <p class="fp-note">{{ p.model.words }}. Every picture is the <b>mean contribution</b> of the class to the samples (its shape times its mean score), in the units of the data; the bands and the 5 % / 95 % pictures are its 90 % credible interval.</p>
    <div class="mblfplus-gallery">
      <button v-for="(c, i) in classes" :key="c.k" type="button" class="mblfplus-thumb" :class="{ on: i === P.view.cls }" :data-mblfplus-class="i" @click="P.view.cls = i">
        <div class="row" style="gap:6px;align-items:center"><b class="small">{{ c.name }}</b><span class="grow"></span><span v-if="c.share" class="muted xs">{{ ivlPct(c.share) }}</span><span v-else class="muted xs">absorbance only</span></div>
        <EEMView v-if="picture(c)" :ex="ax.ex" :em="ax.em" :z="picture(c)" compact :height="170" marginals="none" :units="ax.units"/>
        <div v-else class="mblfplus-dark muted xs">Seen in the absorbance only</div>
      </button>
    </div>
    <div class="card flat" :data-mblfplus-class-detail="cur.name">
      <div class="card-head"><h3>{{ cur.name }}</h3><span class="grow"></span><Seg v-if="classes.length > 1" v-model="P.view.cls" :options="options" small data-mblfplus-class-seg/></div>
      <div class="card-body col gap-12">
        <div class="fp-stats">
          <PlusStat v-if="cur.share" label="Share of the fluorescence" :value="(100 * cur.share.median).toFixed(0) + ' %'" :sub="'90 % interval ' + (100 * cur.share.q05).toFixed(0) + ' to ' + (100 * cur.share.q95).toFixed(0) + ' %'" help="The share of the fluorescence signal, not of the organic matter: classes differ in how efficiently they fluoresce."/>
          <PlusStat label="Mean score" :value="num(cur.mean_score.median, 3)" :sub="'90 % interval ' + num(cur.mean_score.q05, 3) + ' to ' + num(cur.mean_score.q95, 3)"/>
          <PlusStat v-if="cur.yield" label="Apparent quantum yield" :value="num(cur.yield.median, 3)" :sub="'90 % interval ' + num(cur.yield.q05, 3) + ' to ' + num(cur.yield.q95, 3)" help="Fluorescence per unit of absorbance of the class, in the units of the data: comparable between the classes of this model, not an absolute quantum yield."/>
          <PlusStat v-if="cur.slack_share" label="Departure from a product" :value="(100 * cur.slack_share.median).toFixed(1) + ' %'" :sub="'90 % interval ' + (100 * cur.slack_share.q05).toFixed(1) + ' to ' + (100 * cur.slack_share.q95).toFixed(1) + ' %'" help="The share of the class that the slack (a smooth departure from emission times excitation) carries. Near zero: the class is a product of two spectra."/>
        </div>
        <template v-if="modeOf(cur, 'fluorescence')">
          <div class="row wrap" style="align-items:center;gap:8px"><b class="small">Fluorescence</b><span class="grow"></span><Seg v-model="P.view.stat" :options="STATS" small data-mblfplus-stat/></div>
          <EEMView :ex="ax.ex" :em="ax.em" :z="picture(cur, P.view.stat)" :height="400" marginals="none" :units="ax.units" :export-name="fname(cur)"/>
        </template>
        <div class="fp-two">
          <PlusBands v-if="spectra" :items="spectra" title="Emission and excitation spectra" help="The two spectra whose product is the class (BFP), with their 90 % bands. Their scale is a convention: only the shape matters." y-title="relative intensity"/>
          <PlusBands v-if="absItems" :items="absItems" title="Absorbance of the class" help="The mean contribution of the class to the absorbance spectra, with its 90 % band." y-title="absorbance" :legend="false"/>
        </div>
        <p class="fp-note">{{ FEASIBLE }} A narrow band here does not show that the data alone fix this shape.</p>
      </div>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- scores
const PlusScores = {
  name: 'PlusScores',
  components: { Icon, PlotlyChart, ChartCard, DataTable },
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
    return { p, sc, groups, traces, layout, columns, rows, vars, exportScores, plural };
  },
  template: `
  <div class="col gap-12" data-mblfplus-scores>
    <p class="fp-note">The score of a class in a sample is its mean intensity over the EEM (dark classes: over the absorbance spectrum), with its 90 % credible interval. The scores are non-negative. They are published as variables ({{ vars.join(', ') }}, each with its uncertainty as <i>_sd</i>, and <i>mblfplus_misfit</i>), so they can be plotted, clustered or used as covariates elsewhere.</p>
    <ChartCard v-for="g in groups" :key="g.id" :title="g.title" :data="traces(g)" flat :filename="'mblfplus-scores-' + g.id"><PlotlyChart :data="traces(g)" :layout="layout(g)" :height="360"/></ChartCard>
    <div class="row wrap"><b class="small">{{ plural(sc.ids.length, 'sample') }}</b><span class="grow"></span><button type="button" class="btn sm" data-mblfplus-export @click="exportScores"><Icon name="download-alt" size="15"/>Download the scores (CSV)</button></div>
    <DataTable :columns="columns" :rows="rows" max-height="420px" data-mblfplus-scores-table/>
  </div>`,
};

// ---------------------------------------------------------------- covariates
const ratioTxt = (x) => (x === null || x === undefined || !Number.isFinite(x) ? '–' : x >= 100 || x < 0.01 ? x.toExponential(1) : x.toFixed(x >= 10 ? 1 : 2));
const PlusCovariates = {
  name: 'PlusCovariates',
  components: { PlotlyChart, ChartCard, Callout },
  setup() {
    const p = computed(() => P.res.p);
    const covs = computed(() => p.value.covariates);
    const fin = (x) => x !== null && x !== undefined && Number.isFinite(x) && x > 0;
    const prior = (r) => fin(r.feasible_low) && fin(r.feasible_high) && fin(r.ratio.q05) && fin(r.ratio.q95) && Math.log(r.ratio.q95 / r.ratio.q05) < Math.log(r.feasible_high / r.feasible_low) - 1e-9;
    const traces = (c) => {
      themeState.version;
      const t = tokens(), names = c.classes.map((r) => r.name);
      const feas = c.classes.map((r) => (fin(r.feasible_low) && fin(r.feasible_high) ? [r.feasible_low, r.feasible_high] : null));
      const out = [];
      out.push({ x: feas.map((f) => (f ? f[1] - f[0] : null)), base: feas.map((f) => (f ? f[0] : null)), y: names, type: 'bar', orientation: 'h', name: 'Feasible range (the data alone)',
        marker: { color: withAlpha(t.text3 || '#888888', 0.25), line: { width: 0 } }, width: 0.5, hovertemplate: '%{y}: feasible from %{base:.3g}<extra></extra>' });
      out.push({ x: c.classes.map((r) => r.ratio.median), y: names, type: 'scatter', mode: 'markers', name: 'Posterior median, 90 % interval', marker: { size: 10, color: t.series[0] },
        error_x: { type: 'data', symmetric: false, array: c.classes.map((r) => r.ratio.q95 - r.ratio.median), arrayminus: c.classes.map((r) => r.ratio.median - r.ratio.q05), thickness: 2, width: 6, color: t.series[0] },
        hovertemplate: '%{y}: ratio %{x:.3g}<extra></extra>' });
      return out;
    };
    const layout = (c) => ({ barmode: 'overlay', xaxis: { type: 'log', title: { text: `Ratio of the scores, ${c.label} at ${num(c.to, 3)} against ${num(c.from, 3)}` } }, yaxis: { autorange: 'reversed', automargin: true },
      shapes: [{ type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: tokens().text3, width: 1, dash: 'dot' } }], margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.35 } });
    const perUnit = (c, k) => { const u = c.per_unit[k]; return u ? `${(100 * u.median).toFixed(1)} % (${(100 * u.q05).toFixed(1)} to ${(100 * u.q95).toFixed(1)} %)` : '–'; };
    return { p, covs, prior, traces, layout, perUnit, ratioTxt, num, pct };
  },
  template: `
  <div class="col gap-12" data-mblfplus-covariates>
    <p class="fp-note">How each class changes with a covariate: the ratio of its scores between the 10th and the 90th percentile of the covariate (the other covariates at their mean), with its 90 % credible interval. 1 = no change. The grey bar is the <b>feasible range</b>: the ratios the data alone cannot tell apart. Where the credible interval is narrower than the feasible range, its narrowness is set by the prior, not by the data.</p>
    <div class="card flat" v-for="c in covs" :key="c.key" :data-mblfplus-cov-card="c.key">
      <div class="card-head"><h3>{{ c.label }}</h3><span class="muted small">from {{ num(c.from, 3) }} to {{ num(c.to, 3) }} (10th to 90th percentile)</span></div>
      <div class="card-body col gap-8">
        <ChartCard :title="'Ratio of the scores per class: ' + c.label" :data="traces(c)" flat><PlotlyChart :data="traces(c)" :layout="layout(c)" :height="170 + 44 * c.classes.length"/></ChartCard>
        <div class="table-wrap"><table class="table" data-mblfplus-cov-table>
          <thead><tr><th>Class</th><th>Ratio (90 % interval)</th><th>Feasible range</th><th>P(increase)</th><th>Change per unit</th><th>What sets the interval</th></tr></thead>
          <tbody><tr v-for="r in c.classes" :key="r.k">
            <td>{{ r.name }}</td><td>{{ ratioTxt(r.ratio.median) }} ({{ ratioTxt(r.ratio.q05) }} to {{ ratioTxt(r.ratio.q95) }})</td>
            <td data-mblfplus-feasible>{{ ratioTxt(r.feasible_low) }} to {{ ratioTxt(r.feasible_high) }}</td><td>{{ pct(r.prob_up, 0) }}</td><td>{{ perUnit(c, r.k) }}</td>
            <td :class="prior(r) ? 'warn' : ''" :data-mblfplus-prior-set="prior(r) ? 1 : 0" :title="prior(r) ? 'The credible interval is narrower than the feasible range: inside that range the prior decides' : 'The credible interval is at least as wide as the feasible range'">{{ prior(r) ? 'the prior' : 'the data' }}</td></tr></tbody>
        </table></div>
      </div>
    </div>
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
    return { p, rows, PARAMS, priorRange, curve, curveLayout, vsPrior, vsLayout, unitOf, MODE_NICE, num, ivl };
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
            <ChartCard title="The posterior against the prior" help="Each parameter divided by its prior median (log axis): the grey bar is the 90 % range of the prior, the dot and whiskers the posterior." :data="vsPrior(n)" flat><PlotlyChart :data="vsPrior(n)" :layout="vsLayout" :height="290"/></ChartCard>
            <ChartCard title="The error as a function of the signal" help="The standard deviation of the measurement error at each signal level, with its 90 % band; the dotted line is the knee." :data="curve(n)" flat><PlotlyChart :data="curve(n)" :layout="curveLayout(n)" :height="290"/></ChartCard>
          </div>
        </template>
        <ChartCard v-if="n.model === 'constant'" title="The error as a function of the signal" :data="curve(n)" flat><PlotlyChart :data="curve(n)" :layout="curveLayout(n)" :height="290"/></ChartCard>
      </div>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- samples
const VIEWS = [{ value: 'data', label: 'Data' }, { value: 'fitted', label: 'Fitted' }, { value: 'residual', label: 'Residual' }];
const PlusSamples = {
  name: 'PlusSamples',
  components: { Seg, Callout, EEMView, DataTable, PlotlyChart, ChartCard },
  setup() {
    const p = computed(() => P.res.p);
    const ax = computed(() => axesOf(p.value));
    const sc = computed(() => p.value.scores);
    const mis = computed(() => Object.fromEntries(Object.entries(p.value.misfit || {}).map(([k, v]) => [k, arr(v)])));
    const misKeys = computed(() => Object.keys(mis.value));
    const columns = computed(() => [{ key: 'id', label: 'Sample' },
      ...misKeys.value.map((k) => ({ key: `m_${k}`, label: `Misfit, ${k}`, type: 'num', fmt: (v) => pct(v, 1), title: 'Root mean square of the data minus the classes, relative to that of the data (0 = described exactly)' })),
      ...sc.value.names.map((n, k) => ({ key: `c${k}`, label: n, type: 'num', fmt: (v) => num(v, 3) }))]);
    const rows = computed(() => {
      const med = nd(sc.value.median), K = med.shape[1];
      return sc.value.ids.map((id, i) => {
        const r = { id };
        for (const k of misKeys.value) r[`m_${k}`] = mis.value[k][i];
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
    return { p, ax, columns, rows, ans, d, fl, ab, view, VIEWS, absTraces, absLayout, partsShown, rowClass, pick, img, P, pct, num };
  },
  template: `
  <div class="col gap-12" data-mblfplus-samples>
    <p class="fp-note">Every sample the model was fitted to, with its misfit (how much of the data the classes leave over, relative to the data) and the median score of each class. Click a row to see the sample: its data, what the classes make of it, the residual and each class’s part. The misfit is in-sample.</p>
    <DataTable :columns="columns" :rows="rows" max-height="300px" :row-class="rowClass" @row-click="pick" :default-sort="null" data-mblfplus-samples-table/>
    <Callout kind="critical" v-if="ans && ans.error">{{ ans.error }}</Callout>
    <p class="muted small" v-else-if="!d">Reading the sample …</p>
    <div class="card flat" v-if="d" :data-mblfplus-sample="d.id">
      <div class="card-head"><h3>Sample {{ d.id }}</h3><span class="muted small" v-for="m in d.modes" :key="m.name">misfit of the {{ m.name }}: {{ pct(m.misfit, 1) }}</span></div>
      <div class="card-body col gap-12">
        <p class="small">Scores: <span v-for="(n, k) in d.names" :key="n" class="mblfplus-score">{{ n }} {{ num(d.scores.median[k], 3) }} ({{ num(d.scores.q05[k], 3) }} to {{ num(d.scores.q95[k], 3) }})</span></p>
        <template v-if="fl">
          <div class="row wrap" style="align-items:center;gap:8px"><b class="small">Fluorescence</b><span class="grow"></span><Seg v-model="view" :options="VIEWS" small data-mblfplus-sample-view/></div>
          <EEMView :ex="ax.ex" :em="ax.em" :z="img(fl[view])" :kind="view === 'residual' ? 'diverging' : 'sequential'" :height="380" marginals="none" :units="ax.units" :export-name="'mblfplus-' + d.id + '-' + view"/>
          <b class="small">Each class’s part of this sample</b>
          <div class="mblfplus-parts">
            <div v-for="x in partsShown" :key="x.k" :data-mblfplus-part="x.k"><div class="xs"><b>{{ x.name }}</b></div><EEMView :ex="ax.ex" :em="ax.em" :z="x.z" compact :height="190" marginals="none" :units="ax.units"/></div>
          </div>
        </template>
        <ChartCard v-if="ab" title="Absorbance: measured, fitted and each class’s part" :data="absTraces" flat><PlotlyChart :data="absTraces" :layout="absLayout" :height="300"/></ChartCard>
      </div>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- checks
const PlusChecks = {
  name: 'PlusChecks',
  components: { PlusVerdict, Callout },
  setup() {
    const p = computed(() => P.res.p);
    const d = computed(() => p.value.diagnostics);
    const fin = (x) => x !== null && x !== undefined && Number.isFinite(x);
    const rows = computed(() => {
      const x = d.value;
      return [
        { label: 'Largest R-hat', value: num(x.max_rhat, 4), bad: fin(x.max_rhat) && x.max_rhat > 1.01, goal: 'at most 1.01' },
        { label: 'Smallest bulk effective sample size', value: num(x.min_ess_bulk, 3), bad: fin(x.min_ess_bulk) && x.min_ess_bulk < 100, goal: 'at least 100 (400 for final results)' },
        { label: 'Smallest tail effective sample size', value: num(x.min_ess_tail, 3), bad: fin(x.min_ess_tail) && x.min_ess_tail < 100, goal: 'at least 100 (400 for final results)' },
        { label: 'Divergent transitions', value: nTxt(x.n_divergent), bad: x.n_divergent > 0, goal: 'none' },
        { label: 'Iterations at the largest tree depth', value: nTxt(x.n_max_treedepth), bad: x.n_max_treedepth > 0.1 * (x.n_chains || 1) * (x.n_retained || 1), goal: 'few' },
        { label: 'Smallest E-BFMI', value: num(x.min_ebfmi, 3), bad: fin(x.min_ebfmi) && x.min_ebfmi < 0.3, goal: 'at least 0.3' },
        { label: 'Chains, and draws kept per chain', value: `${x.n_chains} × ${nTxt(x.n_retained)}`, bad: false, goal: '' },
      ];
    });
    const seconds = computed(() => (Number.isFinite(p.value.seconds) ? fmtDuration(p.value.seconds) : '–'));
    const sampler = computed(() => p.value.sampler || {});
    const nBasis = (name) => { const g = (p.value.grid || []).find((x) => x.name === name); return g ? g.n_basis : '–'; };
    return { p, d, rows, seconds, sampler, nBasis, levelOf, num, nTxt, MODE_NICE };
  },
  template: `
  <div class="col gap-12" data-mblfplus-checks>
    <PlusVerdict :level="levelOf(d.verdict.level)" title="Convergence.">{{ d.verdict.text }}</PlusVerdict>
    <ul class="fp-list small" v-if="d.verdict.items.length" data-mblfplus-verdict-items><li v-for="t in d.verdict.items" :key="t">{{ t }}</li></ul>
    <div class="table-wrap"><table class="table" data-mblfplus-diagnostics>
      <thead><tr><th>Check</th><th>Value</th><th>Wanted</th></tr></thead>
      <tbody><tr v-for="r in rows" :key="r.label"><td>{{ r.label }}</td><td :class="r.bad ? 'bad' : ''">{{ r.value }}</td><td class="muted">{{ r.goal }}</td></tr></tbody>
    </table></div>
    <p class="small muted">Sampled with {{ sampler.chains }} chains of {{ sampler.warmup }} warm-up and {{ sampler.draws }} kept iterations (target acceptance rate {{ sampler.adapt_delta }}, largest tree depth {{ sampler.max_treedepth }}) in {{ seconds }}.</p>
    <h3 class="fp-h3">Does the basis resolve the data?</h3>
    <p class="fp-note">What the basis cannot represent of the data should be noise. The residual after projecting every sample on the basis is compared with the noise the priors expect: a ratio near the expected value means the basis resolves the data; a larger one means it is too smooth for the narrowest band, and part of the signal would be read as noise.</p>
    <div class="table-wrap"><table class="table" data-mblfplus-adequacy>
      <thead><tr><th>Measurement</th><th>Residual / noise</th><th>Expected</th><th>Residual, share of the signal</th><th>Points</th><th>Basis functions</th><th>Verdict</th></tr></thead>
      <tbody><tr v-for="a in p.adequacy" :key="a.name"><td>{{ MODE_NICE[a.name] || a.name }}</td><td>{{ num(a.ratio, 3) }}</td><td>{{ num(a.expected, 3) }}</td><td>{{ num(100 * a.relative_residual, 2) }} %</td><td>{{ a.M }}</td><td>{{ nBasis(a.name) }}</td>
        <td :class="!a.informative ? '' : a.adequate ? 'ok' : 'warn'">{{ !a.informative ? 'no check (too little signal)' : a.adequate ? 'resolves the data' : 'too smooth' }}</td></tr></tbody>
    </table></div>
    <Callout kind="info" v-for="n in p.notes" :key="n">{{ n }}</Callout>
  </div>`,
};

// ---------------------------------------------------------------- the tabs
export const PlusResults = {
  name: 'PlusResults',
  components: { Icon, Tabs, Callout, PlusClasses, PlusScores, PlusCovariates, PlusNoise, PlusSamples, PlusChecks, PlusVerdict },
  setup() {
    const res = computed(() => P.res);
    const p = computed(() => (P.res ? P.res.p : null));
    const tabs = computed(() => {
      if (!p.value) return [];
      const dl = p.value.diagnostics.verdict.level;
      return [{ id: 'classes', label: 'Classes', icon: 'layer-group' }, { id: 'scores', label: 'Scores', icon: 'chart-line' },
        ...(p.value.covariates.length ? [{ id: 'covariates', label: 'Covariates', icon: 'sliders-v-alt' }] : []),
        { id: 'noise', label: 'Measurement error', icon: 'analysis' }, { id: 'samples', label: 'Samples', icon: 'table' },
        { id: 'checks', label: 'Checks', icon: 'check-circle', dot: dl !== 'ok' }];
    });
    watch(tabs, (t) => { if (t.length && !t.some((x) => x.id === P.tab)) P.tab = 'classes'; });
    const stale = computed(() => (P.res ? P.res.result.stale || [] : []));
    const fitting = computed(() => jobs.fit.state.running);
    return { P, res, p, tabs, stale, fitting, levelOf };
  },
  template: `
  <div class="col gap-12" data-mblfplus-results>
    <div class="fp-empty" v-if="!P.resBusy && !P.resError && !res" data-mblfplus-noresult>
      <p v-if="fitting"><b>The model is being fitted.</b> The results appear here when it is done.</p>
      <p v-else>No model has been fitted yet. Choose the settings above and press <b>Fit the model</b>.</p>
    </div>
    <p class="muted" v-else-if="P.resBusy && !res">Opening the model …</p>
    <Callout kind="critical" v-else-if="P.resError" data-mblfplus-result-error><b>This model could not be opened.</b> {{ P.resError }}</Callout>
    <template v-if="res && p">
      <div class="callout warning" v-if="stale.length" data-mblfplus-stale><Icon name="exclamation-triangle"/><div class="grow"><b>The data changed since this model was fitted.</b> What is stored can still be looked at; use <b>Fit again with the same settings</b> in the bar above for the current data.</div></div>
      <PlusVerdict v-if="p.diagnostics.verdict.level !== 'ok' && P.tab !== 'checks'" :level="levelOf(p.diagnostics.verdict.level)" title="Convergence.">{{ p.diagnostics.verdict.text }} See the tab Checks.</PlusVerdict>
      <Tabs v-model="P.tab" :tabs="tabs" data-mblfplus-tabs/>
      <PlusClasses v-if="P.tab === 'classes'"/>
      <PlusScores v-else-if="P.tab === 'scores'"/>
      <PlusCovariates v-else-if="P.tab === 'covariates'"/>
      <PlusNoise v-else-if="P.tab === 'noise'"/>
      <PlusSamples v-else-if="P.tab === 'samples'"/>
      <PlusChecks v-else-if="P.tab === 'checks'"/>
      <div class="card flat mblfplus-caveats" data-mblfplus-caveats>
        <div class="card-head"><h3><Icon name="info-circle" size="16"/> What this cannot tell you</h3></div>
        <div class="card-body"><ul class="fp-list small"><li v-for="c in p.caveats" :key="c.id" :data-caveat="c.id">{{ c.text }}</li></ul></div>
      </div>
    </template>
  </div>`,
};
