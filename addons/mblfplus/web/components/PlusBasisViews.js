// What the page draws to judge the basis chosen for a measurement (1.2.0), under "What the data chose", one view at a time:
//   Kernels        the log-likelihood of every candidate kernel against the best (POST /check `modes[].choice.candidates`);
//   Semivariogram  the empirical semivariogram of the samples along every axis, with the curve of every candidate's fitted process (POST /basis-preview `views`);
//   Draws          draws of the fitted process in the chosen basis next to real samples (1.4.0, on the latent scale: prior class shapes, exp(amp Bl z) with unit area,
//                  next to samples divided by their area);
//   Truncation     the share of the prior variance left out against the number of functions, with the rule's threshold, the noise level and the number used;
//   Residuals      every sample's residual in the basis against the noise.
// Everything is recomputed from the settings, so an override (kernel, length-scales, share or number of functions) redraws the views.
import { ref, computed } from 'vue';
import { Seg } from '/static/js/components/Common.js';
import { EEMView } from '/static/js/components/EEMView.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState } from '/static/js/theme.js';
import { P } from './PlusState.js';
import { currentPreviewKey } from './PlusActions.js';
import { num, pct, img, arr } from './PlusCommon.js';

const SHORT = { se: 'Squared exponential', matern52: 'Matern 5/2', matern32: 'Matern 3/2', exp: 'Exponential' };
/** A share as a percentage with two significant digits (0.004 %, not 0.00 %). */
const sig = (x) => `${Number((100 * x).toPrecision(2))} %`;
const AXIS = { emission: 'emission', excitation: 'excitation', wavelength: 'wavelength' };
export const VIEWS = [
  { value: 'kernels', label: 'Kernels' }, { value: 'variogram', label: 'Semivariogram' }, { value: 'draws', label: 'Draws' },
  { value: 'truncation', label: 'Truncation' }, { value: 'residuals', label: 'Residuals' },
];

export const PlusBasisViews = {
  name: 'PlusBasisViews',
  components: { Seg, EEMView, PlotlyChart, ChartCard },
  props: { name: { type: String, required: true }, ch: { type: Object, required: true } },
  setup(props) {
    const view = ref('kernels');
    const fresh = computed(() => P.preview.key === currentPreviewKey(6));
    const mode = computed(() => (fresh.value && P.preview.ans ? P.preview.ans.modes.find((m) => m.name === props.name) : null));
    const v = computed(() => (mode.value && mode.value.views && mode.value.views.n ? mode.value.views : null));
    const two = computed(() => !!(mode.value && mode.value.two_d));
    const unit = computed(() => (props.name === 'absorbance' ? 'absorbance' : 'fluorescence'));
    const where = computed(() => (props.name === 'absorbance' ? 'absorbance' : 'EEM'));
    const chosenK = computed(() => props.ch.kernel);
    const lat = computed(() => props.ch.scale === 'latent');

    // ------------------------------------------------------------ kernels
    const cands = computed(() => (props.ch.candidates || []).slice().sort((a, b) => b.loglik - a.loglik));
    const kernelTraces = computed(() => {
      themeState.version;
      const t = tokens(), c = cands.value;
      return [{ type: 'bar', orientation: 'h', y: c.map((x) => SHORT[x.kernel] || x.kernel), x: c.map((x) => -x.delta), text: c.map((x) => (x.delta === 0 ? 'the best' : num(-x.delta, 3))),
        textposition: 'outside', cliponaxis: false, marker: { color: c.map((x) => (x.kernel === chosenK.value ? t.accent : t.series[0])) }, name: 'log-likelihood below the best',
        customdata: c.map((x) => x.lengths.map((l) => num(l, 3)).join(' × ')), hovertemplate: '%{y}: %{x:.1f} below the best<br>length-scales %{customdata} nm<extra></extra>' }];
    });
    const kernelLayout = computed(() => ({ height: 70 + 34 * cands.value.length, margin: { l: 130, r: 60, t: 6, b: 44 }, showlegend: false,
      xaxis: { title: { text: 'Log-likelihood below the best kernel' }, rangemode: 'tozero' }, yaxis: { autorange: 'reversed' } }));

    // ------------------------------------------------------------ semivariogram
    const vgCharts = computed(() => {
      themeState.version;
      if (!v.value) return [];
      const t = tokens();
      return (v.value.semivariogram || []).map((s) => {
        const traces = [{ type: 'scatter', mode: 'markers', x: arr(s.lags), y: arr(s.gamma), name: 'the samples', marker: { size: 8, color: t.text }, hovertemplate: '%{x:.0f} nm: %{y:.3g}<extra>the samples</extra>' }];
        const h = arr(s.h);
        s.curves.forEach((c, j) => {
          const on = c.kernel === chosenK.value;
          traces.push({ type: 'scatter', mode: 'lines', x: h, y: arr(c.gamma), name: (SHORT[c.kernel] || c.kernel) + (on ? ' (chosen)' : ''),
            line: { color: on ? t.accent : t.series[(j + 1) % t.series.length], width: on ? 2.8 : 1.3, dash: on ? 'solid' : 'dash' }, opacity: on ? 1 : 0.8,
            hovertemplate: `%{x:.0f} nm: %{y:.3g}<extra>${SHORT[c.kernel] || c.kernel}</extra>` });
        });
        return { axis: s.axis, traces, layout: { height: 340, margin: { l: 70, r: 10, t: 6, b: 46 }, showlegend: true, legend: { orientation: 'h', y: -0.3, yanchor: 'top' },
          xaxis: { title: { text: `Distance along the ${AXIS[s.axis] || s.axis} (nm)` }, rangemode: 'tozero' }, yaxis: { title: { text: lat.value ? 'Semivariance of the log-shapes' : 'Semivariance' }, rangemode: 'tozero', exponentformat: 'power' } } };
      });
    });

    // ------------------------------------------------------------ draws next to samples
    const pics = computed(() => (v.value && two.value ? { samples: v.value.samples.map((z, i) => ({ id: v.value.sample_ids[i], z: img(z) })), draws: v.value.draws.map((z, i) => ({ i: i + 1, z: img(z) })) } : null));
    const drawTraces = computed(() => {
      themeState.version;
      if (!v.value || two.value) return [];
      const t = tokens(), x = arr(mode.value.axes[0]), out = [];
      v.value.samples.forEach((y, i) => out.push({ type: 'scatter', mode: 'lines+markers', x, y: arr(y), name: `sample ${v.value.sample_ids[i]}`, line: { color: t.text, width: 1.8 }, marker: { size: 4 }, opacity: 0.55 + 0.15 * i }));
      v.value.draws.forEach((y, i) => out.push({ type: 'scatter', mode: 'lines', x, y: arr(y), name: lat.value ? `class shape ${i + 1}` : `draw ${i + 1}`, line: { color: t.series[i % t.series.length], width: 1.8, dash: 'dash' } }));
      return out;
    });
    const drawLayout = computed(() => ({ height: 330, showlegend: true, margin: { l: 66, r: 10, t: 6, b: 46 }, legend: { orientation: 'h', y: -0.3, yanchor: 'top' }, xaxis: { title: { text: 'Wavelength (nm)' } },
      yaxis: { title: { text: lat.value ? 'Shape (unit area)' : 'Absorbance' }, zeroline: true, rangemode: lat.value ? 'tozero' : 'normal' } }));

    // ------------------------------------------------------------ truncation
    const truncTraces = computed(() => {
      themeState.version;
      if (!v.value || !v.value.cumulative) return [];
      const t = tokens(), c = arr(v.value.cumulative), x = c.map((_, i) => i + 1), left = c.map((y) => Math.max(1 - y, 1e-9));
      const out = [{ type: 'scatter', mode: 'lines+markers', x, y: left, name: 'share left out', line: { color: t.series[0], width: 2.2 }, marker: { size: 4 }, hovertemplate: '%{x} functions leave out %{y:.2~p}<extra></extra>' }];
      const n = v.value.n;
      if (n <= c.length) out.push({ type: 'scatter', mode: 'markers', x: [n], y: [left[n - 1]], name: `the basis: ${n} functions`, marker: { size: 13, color: t.accent, symbol: 'diamond', line: { color: t.surface, width: 2 } }, hovertemplate: `${n} functions: %{y:.2~p} left out<extra></extra>` });
      return out;
    });
    const truncLayout = computed(() => {
      themeState.version;
      const t = tokens(), shapes = [], ann = [];
      if (!v.value) return {};
      const line = (y, color, dash, text) => { shapes.push({ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: y, y1: y, line: { color, width: 1.4, dash } }); ann.push({ xref: 'paper', yref: 'y', x: 1, y: Math.log10(y), text, showarrow: false, xanchor: 'right', yanchor: 'bottom', font: { size: 10.5, color } }); };
      if (v.value.delta) line(v.value.delta, t.accent, 'dash', `delta ${sig(v.value.delta)}`);
      if (v.value.delta_noise) line(v.value.delta_noise, t.text3, 'dot', `noise level ${sig(v.value.delta_noise)}`);
      return { height: 300, margin: { l: 70, r: 10, t: 6, b: 46 }, showlegend: false, shapes, annotations: ann,
        xaxis: { title: { text: 'Number of functions' }, rangemode: 'tozero' }, yaxis: { type: 'log', title: { text: 'Share of the prior variance left out' }, tickformat: '.1~p' } };
    });

    // ------------------------------------------------------------ residuals
    const resid = computed(() => {
      if (!v.value) return null;
      const r = arr(v.value.rms), e = v.value.expected ? arr(v.value.expected) : null;
      return { ids: v.value.ids, ratio: e ? r.map((x, i) => (x !== null && e[i] ? x / e[i] : null)) : null, rms: r };
    });
    const residTraces = computed(() => {
      themeState.version;
      const R = resid.value; if (!R) return [];
      const t = tokens(), y = R.ratio || R.rms;
      return [{ type: 'scatter', mode: 'markers', x: R.ids, y, name: R.ratio ? 'residual / noise' : 'residual', marker: { size: 9, color: y.map((q) => (R.ratio && q > 1.5 ? t.accent : t.series[0])) },
        customdata: R.rms, hovertemplate: R.ratio ? '%{x}: %{y:.2f} times the noise<br>RMS residual %{customdata:.3g}<extra></extra>' : '%{x}: RMS residual %{y:.3g}<extra></extra>' }];
    });
    const residLayout = computed(() => {
      themeState.version;
      const t = tokens(), R = resid.value;
      return { height: 280, margin: { l: 66, r: 10, t: 6, b: 70 }, showlegend: false,
        shapes: R && R.ratio ? [{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 1, y1: 1, line: { color: t.text3, width: 1.4, dash: 'dot' } }] : [],
        xaxis: { title: { text: 'Sample' }, type: 'category', automargin: true }, yaxis: { title: { text: R && R.ratio ? 'Residual / noise' : 'RMS residual' }, rangemode: 'tozero' } };
    });
    const nBad = computed(() => (resid.value && resid.value.ratio ? resid.value.ratio.filter((q) => q !== null && q > 1.5).length : 0));
    return { view, VIEWS, v, two, lat, where, unit, cands, kernelTraces, kernelLayout, vgCharts, pics, drawTraces, drawLayout, truncTraces, truncLayout, residTraces, residLayout, resid, nBad, mode, num, pct, SHORT };
  },
  template: `
  <div class="col gap-8" :data-mblfplus-views="name">
    <Seg small v-model="view" :options="VIEWS" style="flex-wrap:wrap" :data-mblfplus-view-pick="name"/>
    <template v-if="view === 'kernels'">
      <p class="muted small" v-if="cands.length < 2">Only the {{ SHORT[ch.kernel] || ch.kernel }} kernel was fitted ({{ ch.kernel_source === 'given' ? 'it is given' : 'too few samples to compare kernels' }}): choose <i>Chosen from the data</i> to compare the four.</p>
      <ChartCard v-else :title="'How well each kernel fits the ' + where" :help="(lat ? 'Every candidate kernel with its length-scales, amplitude and noise fitted by maximum likelihood to the log-shapes of the samples (the logarithm of every sample, up to its size, with the measurement error carried through the logarithm);' : 'Every candidate kernel with its length-scales, amplitude and noise fitted to the samples by maximum likelihood;') + \' the bar is how far its log-likelihood falls below the best (0). Every candidate has the same number of parameters, so a difference of a few units is small and tens are large. The kernel used is the one at 0 (the best), unless the kernel is given.'" :data="kernelTraces" :filename="'mblfplus-kernels-' + name" flat>
        <PlotlyChart :data="kernelTraces" :layout="kernelLayout" :height="kernelLayout.height" :data-mblfplus-view="name + ':kernels'"/></ChartCard>
    </template>
    <p class="muted small" v-else-if="!v">Drawing the views …</p>
    <template v-else-if="view === 'variogram'">
      <p class="fp-note" v-if="lat">Half the mean squared difference between the logarithms of a sample at two points, against their distance (dots: your samples, on the scale the model's classes vary on; a sample's size drops out of the differences). The curves are what each kernel, with its fitted length-scales, amplitude and noise, expects on that scale: the curve that follows the dots best describes the log-shapes. The height where a curve starts is the noise (with the measurement error carried through the logarithm); where it levels off, the size of the log-shapes; how fast it rises, the length-scale.</p>
      <p class="fp-note" v-else>Half the mean squared difference between the values of a sample at two points, against their distance (dots: your samples). The curves are what each kernel, with its fitted length-scales, amplitude and noise, expects: the curve that follows the dots best describes the data. The height where a curve starts is the noise; where it levels off, the size of the curves; how fast it rises, the length-scale.</p>
      <ChartCard v-for="g in vgCharts" :key="g.axis" :title="'Semivariogram along the ' + g.axis" :data="g.traces" :filename="'mblfplus-semivariogram-' + name + '-' + g.axis" flat>
        <PlotlyChart :data="g.traces" :layout="g.layout" :height="340" :data-mblfplus-view="name + ':variogram'"/></ChartCard>
    </template>
    <template v-else-if="view === 'draws'">
      <p class="fp-note" v-if="lat">Shapes of classes drawn from the model's prior, with the kernel and length-scales chosen and the amplitude from its prior (median {{ num(v.amp || 2, 3) }}), in the basis the model will use ({{ v.n }} functions): the exponential of a sum of the functions, divided by its area, as the model builds every class. Next to them, real samples (the smallest, a middle one and the largest) divided by their area. The shapes are never negative; they should be about as smooth as the samples, and a sample, a mixture of classes, is broader than one class.</p>
      <p class="fp-note" v-else>Draws of the Gaussian process with the kernel, length-scales and amplitude fitted, in the basis the model will use ({{ v.n }} functions), next to real samples (the smallest, a middle one and the largest). The draws should be about as smooth or as rough as the samples; they vary around zero because the process has no mean, and every class is the exponential of such a sum with its own weights.</p>
      <template v-if="pics">
        <div class="xs muted">Samples</div>
        <div class="mblfplus-parts" :data-mblfplus-view="name + ':draws'">
          <div v-for="x in pics.samples" :key="'s' + x.id"><div class="xs"><b>{{ x.id }}</b></div><EEMView :ex="mode.axes[1]" :em="mode.axes[0]" :z="x.z" compact :height="170" marginals="none"/></div>
        </div>
        <div class="xs muted">{{ lat ? 'Class shapes drawn from the prior' : 'Draws of the process' }}</div>
        <div class="mblfplus-parts">
          <div v-for="x in pics.draws" :key="'d' + x.i"><div class="xs"><b>Draw {{ x.i }}</b></div><EEMView :ex="mode.axes[1]" :em="mode.axes[0]" :z="x.z" :kind="lat ? undefined : 'diverging'" compact :height="170" marginals="none"/></div>
        </div>
      </template>
      <ChartCard v-else :title="lat ? 'Class shapes from the prior next to real samples' : 'Draws of the process next to real samples'" :data="drawTraces" :filename="'mblfplus-draws-' + name" flat>
        <PlotlyChart :data="drawTraces" :layout="drawLayout" :height="330" :data-mblfplus-view="name + ':draws'"/></ChartCard>
    </template>
    <template v-else-if="view === 'truncation'">
      <p class="fp-note" v-if="v.cumulative">The share of the prior variance {{ lat ? 'of the log-shapes ' : '' }}that the first functions leave out (the expected relative error of cutting the basis there{{ lat ? ', on the log scale' : '' }}). The dashed line is the share you allow (delta), the dotted line the noise level: below it, what the basis leaves out is smaller than the noise the data show. The diamond is the basis used.</p>
      <ChartCard v-if="v.cumulative" :title="'Share left out by the first functions of the ' + where" :data="truncTraces" :filename="'mblfplus-truncation-' + name" flat>
        <PlotlyChart :data="truncTraces" :layout="truncLayout" :height="300" :data-mblfplus-view="name + ':truncation'"/></ChartCard>
      <p class="muted small" v-else>This model has no spectrum to show.</p>
    </template>
    <template v-else-if="view === 'residuals'">
      <p class="fp-note">How much of every sample the basis cannot represent: the root mean square of what is left after the best combination of the {{ v.n }} functions, divided by {{ lat ? 'the measurement error the model expects at the fitted values (the observation is linear in the basis, so this check stays on the scale of the data)' : 'the noise the kernel fit found' }} (about 1 when the basis resolves the sample; the dotted line). <span v-if="nBad">{{ nBad }} sample{{ nBad === 1 ? '' : 's' }} above 1.5 (orange): the basis is too smooth or too small for them.</span></p>
      <ChartCard :title="'Residual of every sample in the ' + where + ' basis'" :data="residTraces" :filename="'mblfplus-residuals-' + name" flat>
        <PlotlyChart :data="residTraces" :layout="residLayout" :height="280" :data-mblfplus-view="name + ':residuals'"/></ChartCard>
    </template>
  </div>`,
};
