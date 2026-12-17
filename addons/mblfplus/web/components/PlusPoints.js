// How the points of the model are taken (1.3.0), in step 2 · Domain, per measurement: all the data, a share evenly spread, or a share placed closer where the samples
// bend (core/points.py), or Automatic (all the data up to a size, else the adaptive placement of that many).  The user gives a share; the page says what it gives
// (how many points, how many wavelengths per axis, their mean spacing in nm) from POST /domain `points`.  A model of an earlier version took the points every so many nm
// (`steps`): its spacings are shown and kept until another way is chosen.
//   PlusPointsControl  the choice and the share of one measurement (`which`: eem | abs)
//   PlusPointsViews    the points over the mean EEM, and with the adaptive placement where the samples bend along every axis (the density the wavelengths follow)
//   fitTime            the time of a fit from the calibration of POST /domain or /check `cost` and the current classes and sampler
import { computed } from 'vue';
import { Field, NumField, Seg, Callout } from '/static/js/components/Common.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { prefs } from '/static/js/prefs.js';
import { P, isLegacyPoints } from './PlusState.js';
import { num, nTxt, img, arr } from './PlusCommon.js';

const LABELS = { auto: 'Automatic', all: 'All the data', even: 'Evenly spread', adaptive: 'Where the samples bend', steps: 'Spacings (earlier version)' };
const LONG_LABELS = { auto: 'automatically', all: 'all the data', even: 'a share, evenly spread', adaptive: 'a share, closer where the samples bend', steps: 'every so many nm (an earlier version)' };

/** The seconds a fit may take: `cal` the calibration ({rate, overhead}), with the current classes and sampler of the settings; `modes` [{name, points, basis}] (1.4.0: the
 *  work is samples x sum of points x (functions + classes) x iterations, audit item 9), the absorbance only when it is used. */
export function fitTime(cal, nSamples, modes, s = P.set) {
  const ms = (modes || []).filter((m) => m.name !== 'absorbance' || s.absorbance);
  if (!cal || !nSamples || !ms.length) return null;
  const presets = (P.defaults && P.defaults.presets) || {};
  const sa = s.custom ? s : (presets[s.preset] || { warmup: 1000, draws: 1000 });
  const classes = Math.round(Number(s.K) || 1) + (s.absorbance ? Math.round(Number(s.n_dark) || 0) : 0);
  const work = ms.reduce((t, m) => t + (Number(m.points) || 0) * ((Number(m.basis) || 0) + classes), 0);
  return cal.overhead + cal.rate * nSamples * work * ((Number(sa.warmup) || 0) + (Number(sa.draws) || 0));
}
/** A duration in words, rounded as a rough estimate deserves. */
export function roughTime(s) {
  if (s === null || s === undefined || !Number.isFinite(s)) return '–';
  if (s < 90) return 'about a minute';
  if (s < 3600) return `about ${Math.round(s / 60)} min`;
  const h = s / 3600;
  return h < 48 ? `about ${h < 10 ? h.toFixed(1) : Math.round(h)} h` : `about ${Math.round(h / 24)} days`;
}
/** The words and level of the time of a fit: {text, level ('' | warning | critical), long}. */
export function timeWords(cost, nSamples) {
  if (!cost) return null;
  const sec = fitTime(cost.calibration, nSamples, cost.modes);
  if (sec === null) return null;
  const from = cost.calibration.source === 'project' ? `from the ${cost.calibration.n === 1 ? 'earlier fit' : cost.calibration.n + ' latest fits'} of this project` : 'from reference fits on a desktop computer; yours may be faster or slower';
  const level = sec > cost.very_long ? 'critical' : sec > cost.long ? 'warning' : '';
  return { sec, level, text: `${roughTime(sec)} (between ${roughTime(sec / 2).replace('about ', '')} and ${roughTime(2 * sec).replace('about ', '')}; ${from})` };
}

export const PlusPointsControl = {
  name: 'PlusPointsControl',
  components: { Field, NumField, Seg },
  props: { which: { type: String, required: true } },          // eem | abs
  setup(props) {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const dm = computed(() => P.domain.ans);
    const info = computed(() => (dm.value ? (props.which === 'eem' ? dm.value.points : dm.value.absorbance && dm.value.absorbance.points) : null) || null);
    const options = computed(() => {
      const o = ['auto', 'all', 'even', 'adaptive'].map((v) => ({ value: v, label: LABELS[v] }));
      if (s.value.points[props.which] === 'steps') o.push({ value: 'steps', label: LABELS.steps });
      return o;
    });
    const shareKey = computed(() => props.which + '_share');
    const pct = computed({
      get: () => Number((100 * Number(s.value.points[shareKey.value])).toPrecision(4)),
      set: (v) => { if (Number.isFinite(Number(v))) s.value.points[shareKey.value] = Number((Number(v) / 100).toPrecision(4)); },
    });
    const lim = computed(() => (d.value && d.value.points && d.value.points.shares[shareKey.value]) || { min: 0.01, max: 1 });
    const auto = computed(() => (d.value && d.value.points ? d.value.points.auto_points[props.which] : null));
    const two = computed(() => props.which === 'eem');
    // what the choice gives, in words
    const gives = computed(() => {
      const p = info.value;
      if (!p || !p.n_points) return '';
      const sp = p.spacing || [], c = p.counts || [];
      const where = two.value ? `${c[0]} emission × ${c[1]} excitation wavelengths, on average every ${num(sp[0], 3)} nm along the emission and ${num(sp[1], 3)} nm along the excitation`
        : `on average every ${num(sp[0], 3)} nm`;
      const how = p.asked === 'auto' ? (p.method === 'all' ? `All the data (there are at most ${nTxt(auto.value)}): ` : `More than ${nTxt(auto.value)} points, so ${nTxt(p.n_points)} of them where the samples bend: `) : '';
      return `${how}${nTxt(p.n_points)} of the ${nTxt(p.n_total)} ${two.value ? 'points of the domain in the ranges' : 'wavelengths in the range'} (${num(100 * p.share, 3)} %); ${where}.`;
    });
    const legacy = computed(() => s.value.points[props.which] === 'steps');
    const stepKeys = computed(() => (two.value ? ['em_step', 'ex_step'] : ['abs_step']));
    const STEP_LABELS = { em_step: 'Spacing along the emission (nm)', ex_step: 'Spacing along the excitation (nm)', abs_step: 'Spacing of the absorbance (nm)' };
    return { s, d, options, pct, lim, gives, legacy, stepKeys, STEP_LABELS, two, LONG_LABELS };
  },
  template: `
  <div class="col gap-8" :data-mblfplus-points-control="which">
    <Field label="Points of the model" help="All the data, or a share of them. With a share, the wavelengths are either evenly spread or closer where the samples bend (peaks and shoulders), so that every sample could be redrawn from the kept points with the smallest error. Automatic takes all the data when they are not too many, else that many points where the samples bend. Points are taken, never averaged.">
      <Seg :model-value="s.points[which]" @update:model-value="(v) => (s.points[which] = v)" :options="options" small style="flex-wrap:wrap" :data-mblfplus-points-method="which"/></Field>
    <Field v-if="s.points[which] === 'even' || s.points[which] === 'adaptive'" :label="two ? 'Share of the points kept (%)' : 'Share of the wavelengths kept (%)'" :hint="'Between ' + (100 * lim.min) + ' % and 100 %. The spacing follows from it.'">
      <NumField v-model="pct" :min="100 * lim.min" :max="100" :step="1" small :data-mblfplus-share="which"/></Field>
    <template v-if="legacy">
      <p class="fp-note">This model was set up before version 1.3.0, with the points every so many nm: those spacings are kept, so that it can be fitted again the same way. Choose another way to take the points to leave them.</p>
      <div class="mblfplus-fields" v-if="d"><Field v-for="k in stepKeys" :key="k" :label="STEP_LABELS[k]"><NumField v-model="s.grid[k]" :min="d.grid[k].min" :max="d.grid[k].max" small :data-mblfplus-grid="k"/></Field></div>
    </template>
    <p class="small" v-if="gives" :data-mblfplus-points-gives="which">{{ gives }}</p>
  </div>`,
};

export const PlusPointsViews = {
  name: 'PlusPointsViews',
  components: { PlotlyChart, ChartCard, Seg, Callout },
  setup() {
    const dm = computed(() => P.domain.ans);
    const tp = computed(() => !!prefs.eemTranspose);
    // the points over the mean EEM
    const overTraces = computed(() => {
      themeState.version;
      const m = dm.value;
      if (!m) return [];
      const t = tokens(), em = arr(m.em), ex = arr(m.ex), z = img(m.mean), st = img(m.state), [nex, nem] = z.shape;
      const rows = Array.from({ length: nex }, (_, i) => Array.from(z.subarray(i * nem, (i + 1) * nem), (v) => (Number.isFinite(v) ? v : null)));
      const px = [], py = [];
      for (let i = 0; i < nex; i++) for (let j = 0; j < nem; j++) if (st[i * nem + j] === 2) { px.push(em[j]); py.push(ex[i]); }
      const T = (r) => r[0].map((_, j) => r.map((row) => row[j]));
      return [{ type: 'heatmap', x: tp.value ? ex : em, y: tp.value ? em : ex, z: tp.value ? T(rows) : rows, colorscale: [[0, withAlpha(t.text3, 0.06)], [1, withAlpha(t.series[0], 0.75)]], showscale: false, hoverongaps: false,
        hovertemplate: (tp.value ? 'Excitation %{x:.0f} nm · emission %{y:.0f} nm' : 'Emission %{x:.0f} nm · excitation %{y:.0f} nm') + '<br>mean %{z:.3g}<extra></extra>', name: 'mean EEM' },
      { type: 'scatter', mode: 'markers', x: tp.value ? py : px, y: tp.value ? px : py, name: 'points of the model', marker: { size: Math.max(2.5, Math.min(6, 900 / Math.sqrt(px.length + 1) / 12)), color: t.text, opacity: 0.85 },
        hovertemplate: 'a point of the model<extra></extra>' }];
    });
    const overLayout = computed(() => ({ height: 380, margin: { l: 56, r: 12, t: 8, b: 48 }, showlegend: false,
      xaxis: { title: { text: tp.value ? 'Excitation wavelength (nm)' : 'Emission wavelength (nm)' } }, yaxis: { title: { text: tp.value ? 'Emission wavelength (nm)' : 'Excitation wavelength (nm)' } } }));
    // where the samples bend: the density along every axis and the wavelengths kept
    const axisChart = (x, dens, kept, title) => {
      const t = tokens(), xs = arr(x), ys = arr(dens), k = arr(kept);
      const at = new Map(xs.map((w, i) => [w, ys[i]]));
      return {
        traces: [{ type: 'scatter', mode: 'lines', x: xs, y: ys, name: 'density of the points', line: { color: t.series[0], width: 2.2 }, fill: 'tozeroy', fillcolor: withAlpha(t.series[0], 0.12), hovertemplate: '%{x:.0f} nm: %{y:.2f} × the even density<extra></extra>' },
          { type: 'scatter', mode: 'markers', x: k, y: k.map((w) => at.get(w) ?? null), name: 'wavelengths kept', marker: { symbol: 'line-ns-open', size: 12, color: t.text, line: { width: 1.6, color: t.text } }, hovertemplate: '%{x:.0f} nm kept<extra></extra>' }],
        layout: { height: 230, margin: { l: 56, r: 10, t: 6, b: 44 }, showlegend: false, shapes: [{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 1, y1: 1, line: { color: t.text3, width: 1, dash: 'dot' } }],
          xaxis: { title: { text: title } }, yaxis: { title: { text: 'Density (even = 1)' }, rangemode: 'tozero' } },
      };
    };
    const curves = computed(() => {
      themeState.version;
      const m = dm.value;
      if (!m) return [];
      const out = [];
      if (m.curves) {
        out.push({ key: 'em', title: 'Along the emission', ...axisChart(m.curves.em, m.curves.density_em, m.em_kept, 'Emission wavelength (nm)') });
        out.push({ key: 'ex', title: 'Along the excitation', ...axisChart(m.curves.ex, m.curves.density_ex, m.ex_kept, 'Excitation wavelength (nm)') });
      }
      const a = m.absorbance;
      if (P.set.absorbance && a && a.curves) out.push({ key: 'abs', title: 'Along the absorbance spectrum', ...axisChart(a.curves.wl, a.curves.density, a.kept, 'Wavelength (nm)') });
      return out;
    });
    return { dm, overTraces, overLayout, curves };
  },
  template: `
  <div class="col gap-12" v-if="dm" data-mblfplus-points-views>
    <ChartCard title="The points of the model over the mean EEM" help="The mean EEM of the included samples (darker = brighter), and every point the model takes (black dots). With a share of the points they should cover the peaks you care about; with the placement where the samples bend they are closer there." :data="overTraces" filename="mblfplus-points-over-mean" flat>
      <PlotlyChart :data="overTraces" :layout="overLayout" :height="380" data-mblfplus-points-over/></ChartCard>
    <template v-if="curves.length">
      <p class="fp-note">Where the samples bend: the density the wavelengths follow along every axis (1 = evenly spread), and the wavelengths kept (ticks). It is high where the samples curve sharply against their measurement error, so that a straight line between two kept points would miss most there; a quarter of the points is spread evenly, so no region is left out.</p>
      <ChartCard v-for="c in curves" :key="c.key" :title="'Where the samples bend: ' + c.title.toLowerCase()" :data="c.traces" :filename="'mblfplus-points-density-' + c.key" flat>
        <PlotlyChart :data="c.traces" :layout="c.layout" :height="230" :data-mblfplus-points-density="c.key"/></ChartCard>
    </template>
  </div>`,
};
