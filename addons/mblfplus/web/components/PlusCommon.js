// Shared pieces of the page Non-negative latent classes: arrays of the server as the charts want them, the number card / verdict / titled block (the `common` add-on), a
// spectrum with its 90 % band, and one number with its interval.
import { computed } from 'vue';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { fmt } from '/static/js/util.js';
import { makeParts } from '/addon-web/common/web/parts.js';
import { pct, nTxt, plural, listWords } from '/addon-web/common/web/words.js';

export { fmt, pct, nTxt, plural, listWords };

const parts = makeParts({ name: 'Plus', prefix: 'mblfplus' });
export const PlusStat = parts.Stat;
export const PlusVerdict = parts.Verdict;
export const PlusSection = parts.Section;

export const num = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? '–' : fmt(x, d));
/** "median (q05 to q95)" of a {q05, median, q95} object. */
export const ivl = (o, d = 3) => (o ? `${num(o.median, d)} (${num(o.q05, d)} to ${num(o.q95, d)})` : '–');
export const ivlPct = (o, d = 0) => (o ? `${(100 * o.median).toFixed(d)} % (${(100 * o.q05).toFixed(d)} to ${(100 * o.q95).toFixed(d)} %)` : '–');
export const levelOf = (v) => (v === 'ok' ? 'good' : v === 'warn' ? 'warning' : 'critical');

// ---------------------------------------------------------------- arrays (small arrays arrive as nested lists with null, large ones as typed arrays with .shape)
/** Any server array -> {data: Float64Array (NaN for missing), shape}. */
export function nd(a) {
  if (a === null || a === undefined) return null;
  if (ArrayBuffer.isView(a)) return { data: a instanceof Float64Array ? a : Float64Array.from(a), shape: a.shape ? a.shape.slice() : [a.length] };
  if (a.data && a.shape) return a;
  if (Array.isArray(a) && a.length && a.some((x) => x && (ArrayBuffer.isView(x) || (Array.isArray(x) && x.some((y) => ArrayBuffer.isView(y)))))) {
    const ps = a.map(nd);                                                         // a list of arrays (typed or nested): stacked along a new first axis
    const size = ps[0].data.length, data = new Float64Array(size * ps.length);
    ps.forEach((p, i) => data.set(p.data, i * size));
    return { data, shape: [ps.length, ...ps[0].shape] };
  }
  const shape = [];
  let x = a;
  while (Array.isArray(x)) { shape.push(x.length); x = x[0]; }
  const flat = Array.isArray(a) ? a.flat(Infinity) : [a];
  const data = new Float64Array(flat.length);
  for (let i = 0; i < flat.length; i++) { const v = flat[i]; data[i] = v === null || v === undefined ? NaN : Number(v); }
  return { data, shape };
}
/** Row `i` of the first axis of an array (a sub-array with the remaining shape). */
export function row(n, i) {
  if (!n) return null;
  const size = n.shape.slice(1).reduce((s, v) => s * v, 1);
  return { data: n.data.subarray(i * size, (i + 1) * size), shape: n.shape.slice(1) };
}
/** Column `k` of a 2-D array (N, K) as a plain list. */
export function col(n, k) {
  if (!n) return [];
  const [N, K] = n.shape;
  return Array.from({ length: N }, (_, i) => { const v = n.data[i * K + k]; return Number.isFinite(v) ? v : null; });
}
/** An image for EEMView (a Float32Array with .shape [n_ex, n_em]). */
export function img(a) {
  const n = nd(a);
  if (!n) return null;
  const o = Float32Array.from(n.data);
  o.shape = n.shape.slice(-2);
  return o;
}
export const arr = (a) => { const n = nd(a); return n ? Array.from(n.data, (v) => (Number.isFinite(v) ? v : null)) : []; };

/** The axes of the fluorescence and of the absorbance of a result (its `grid`). */
export function axesOf(p) {
  const f = (p.grid || []).find((g) => g.name === 'fluorescence');
  const a = (p.grid || []).find((g) => g.name === 'absorbance');
  return { em: f ? f.axes[0] : [], ex: f ? f.axes[1] : [], wl: a ? a.axes[0] : [], units: f ? f.units || '' : '' };
}

// ---------------------------------------------------------------- a curve with its 90 % band
/** The traces of one or more curves with bands: items [{x, q05, median, q95, name, colour, dash}] (bands optional), plus optional plain lines. */
export function bandTraces(items) {
  const t = tokens(), out = [];
  items.forEach((it, i) => {
    const c = it.colour || t.series[i % t.series.length], x = arr(it.x);
    if (it.q05 && it.q95) {
      out.push({ x, y: arr(it.q95), type: 'scatter', mode: 'lines', line: { width: 0, color: c }, hoverinfo: 'skip', showlegend: false });
      out.push({ x, y: arr(it.q05), type: 'scatter', mode: 'lines', line: { width: 0, color: c }, fill: 'tonexty', fillcolor: withAlpha(c, 0.22), name: `${it.name}: 90 % band`, hoverinfo: 'skip', showlegend: !!it.bandLegend });
    }
    out.push({ x, y: arr(it.median), type: 'scatter', mode: it.markers ? 'markers' : 'lines', marker: { size: 5, color: c }, line: { width: it.width || 2, color: c, dash: it.dash || 'solid' }, name: it.name });
  });
  return out;
}

export const PlusBands = {
  name: 'PlusBands',
  components: { PlotlyChart, ChartCard },
  props: { items: { type: Array, required: true }, title: String, help: String, xTitle: { type: String, default: 'Wavelength (nm)' }, yTitle: { type: String, default: '' },
    height: { type: Number, default: 260 }, legend: { type: Boolean, default: true }, filename: String },
  setup(props) {
    const traces = computed(() => { themeState.version; return bandTraces(props.items); });
    const layout = computed(() => ({ xaxis: { title: { text: props.xTitle } }, yaxis: { title: { text: props.yTitle }, rangemode: 'tozero' }, margin: { t: 10, r: 10 }, showlegend: props.legend, legend: { orientation: 'h', y: -0.32, yanchor: 'top' } }));
    return { traces, layout };
  },
  template: `<ChartCard :title="title" :help="help" :data="traces" :filename="filename" flat><PlotlyChart :data="traces" :layout="layout" :height="height"/></ChartCard>`,
};

/** One share with its 90 % interval, as a small horizontal bar ({q05, median, q95} in [0, 1]). */
export const PlusInterval = {
  name: 'PlusInterval',
  props: { value: { type: Object, required: true } },
  setup() { return { w: (x) => `${Math.max(0, Math.min(100, 100 * x)).toFixed(1)}%` }; },
  template: `
  <span class="mblfplus-ivl" :title="'Median ' + (100 * value.median).toFixed(1) + ' %, 90 % interval ' + (100 * value.q05).toFixed(1) + ' to ' + (100 * value.q95).toFixed(1) + ' %'">
    <span class="track"><span class="range" :style="{ left: w(value.q05), width: 'calc(' + w(value.q95) + ' - ' + w(value.q05) + ')' }"></span><span class="dot" :style="{ left: w(value.median) }"></span></span>
    <span class="v">{{ (100 * value.median).toFixed(0) }} %</span>
  </span>`,
};
