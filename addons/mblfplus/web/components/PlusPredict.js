// Step 7 of the page Non-negative latent classes: prediction.  "One sample": one measurement of a sample of the fit predicted from the other one (the absorbance from
// the EEM, or the EEM from the absorbance) with its 90 % band, against the measured one (GET /{rid}/sample/{sid}?predict=).  "Samples not in the fit": the samples of the
// project the model was not fitted to, scored against it (GET /{rid}/projection, PlusLeftOut).
import { computed, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Callout, Tabs, Seg } from '/static/js/components/Common.js';
import { EEMView } from '/static/js/components/EEMView.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';
import { FpcaExplain } from '/static/js/components/FpcaCommon.js';
import { P } from './PlusState.js';
import { loadPrediction } from './PlusActions.js';
import { PlusGate, PlusStaleNote, img, arr, axesOf, num, pct, bandTraces } from './PlusCommon.js';
import { PlusLeftOut } from './PlusResults.js';

const TARGETS = [{ value: 'absorbance', label: 'The absorbance from the EEM', title: 'Read the EEM of the sample (and its covariates), integrate its scores over the posterior, predict its absorbance spectrum' },
  { value: 'fluorescence', label: 'The EEM from the absorbance', title: 'Read the absorbance spectrum of the sample (and its covariates), integrate its scores over the posterior, predict its EEM' }];
const PICS = [{ value: 'mean', label: 'Predicted' }, { value: 'measured', label: 'Measured' }, { value: 'residual', label: 'Measured - predicted' }, { value: 'lower', label: '5 %' }, { value: 'upper', label: '95 %' }];

const PlusPredictOne = {
  name: 'PlusPredictOne',
  components: { Icon, Callout, Seg, EEMView, PlotlyChart, ChartCard },
  setup() {
    const p = computed(() => P.res.p);
    const ax = computed(() => axesOf(p.value));
    const ids = computed(() => p.value.scores.ids);
    const two = computed(() => (p.value.grid || []).some((g) => g.name === 'absorbance'));
    watch(ids, (v) => { if (!P.pred.sample || !v.includes(P.pred.sample)) P.pred.sample = P.view.sample && v.includes(P.view.sample) ? P.view.sample : v[0]; }, { immediate: true });
    const target = computed({ get: () => (P.pred.target === 'fluorescence' ? 'fluorescence' : 'absorbance'), set: (v) => { P.pred.target = v; } });
    const pick = computed({ get: () => (PICS.some((o) => o.value === P.pred.stat) ? P.pred.stat : 'mean'), set: (v) => { P.pred.stat = v; } });
    const ans = computed(() => (two.value && P.pred.sample ? loadPrediction(P.pred.sample, target.value) : null));
    const pd = computed(() => (ans.value ? ans.value.data : null));
    const cav = computed(() => [...(p.value.caveats || []), { id: 'in-sample', text: 'In-sample: the fit saw this sample, so the prediction is a little closer to the measurement than it would be for a new sample.' }]);
    const predTraces = computed(() => {
      themeState.version;
      const d = pd.value;
      if (!d || d.target !== 'absorbance') return [];
      const t = tokens();
      const out = bandTraces([{ x: d.x, q05: d.lower, median: d.mean, q95: d.upper, name: 'Predicted from the EEM', colour: t.series[0], bandLegend: true }]);
      if (d.measured_available) out.push({ x: arr(d.x), y: arr(d.measured), type: 'scatter', mode: 'markers', name: 'Measured', marker: { size: 5, color: t.text } });
      return out;
    });
    const residTraces = computed(() => {
      themeState.version;
      const d = pd.value;
      if (!d || d.target !== 'absorbance' || !d.measured_available) return [];
      const t = tokens(), x = arr(d.x), lo = arr(d.lower), hi = arr(d.upper), m = arr(d.mean);
      return [{ x, y: hi.map((v, i) => (v === null || m[i] === null ? null : v - m[i])), type: 'scatter', mode: 'lines', line: { width: 0, color: t.series[0] }, hoverinfo: 'skip', showlegend: false },
        { x, y: lo.map((v, i) => (v === null || m[i] === null ? null : v - m[i])), type: 'scatter', mode: 'lines', line: { width: 0, color: t.series[0] }, fill: 'tonexty', fillcolor: withAlpha(t.series[0], 0.22), name: '90 % band', hoverinfo: 'skip' },
        { x, y: arr(d.residual), type: 'scatter', mode: 'lines+markers', marker: { size: 4, color: t.text }, line: { width: 1, color: t.text }, name: 'Measured - predicted' }];
    });
    const absLayout = { xaxis: { title: { text: 'Wavelength (nm)' } }, yaxis: { title: { text: 'absorbance' } }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.32, yanchor: 'top' } };
    const residLayout = { xaxis: { title: { text: 'Wavelength (nm)' } }, yaxis: { title: { text: 'measured - predicted (absorbance)' }, zeroline: true }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.32, yanchor: 'top' } };
    const pics = computed(() => (pd.value && pd.value.target === 'fluorescence' ? PICS.filter((o) => pd.value.measured_available || !['measured', 'residual'].includes(o.value)) : PICS));
    const eemZ = computed(() => (pd.value && pd.value.target === 'fluorescence' && pd.value[pick.value] ? img(pd.value[pick.value]) : null));
    return { P, p, ax, ids, two, target, pick, ans, pd, cav, predTraces, residTraces, absLayout, residLayout, pics, eemZ, TARGETS, num, pct };
  },
  template: `
  <div class="col gap-12" data-mblfplus-predict-one>
    <Callout kind="info" v-if="!two" data-mblfplus-predict-none>This model has only the EEM: there is no other measurement to predict from. Fit with the absorbance (step 1) to predict one measurement from the other.</Callout>
    <template v-else>
      <div class="row wrap" style="align-items:flex-end;gap:12px">
        <label class="field"><span class="field-label">Sample</span>
          <select class="input sm" v-model="P.pred.sample" data-mblfplus-predict-sample><option v-for="s in ids" :key="s" :value="s">{{ s }}</option></select></label>
        <Seg v-model="target" :options="TARGETS" small data-mblfplus-predict-target/>
      </div>
      <Callout kind="critical" v-if="ans && ans.error">{{ ans.error }}</Callout>
      <p class="muted small" v-else-if="!pd">Predicting …</p>
      <div class="col gap-8" v-else data-mblfplus-predicted :data-target="pd.target" :data-z="pd.z">
        <p class="small" data-mblfplus-predicted-text>{{ pd.text }}</p>
        <template v-if="pd.target === 'absorbance'">
          <ChartCard title="Absorbance predicted from the EEM, against the measured one" help="The model reads the sample’s EEM (and covariates), integrates its class scores over the posterior of the fit, and predicts the absorbance spectrum with its 90 % band. A measured spectrum outside the band can point to an inner-filter problem or to something that absorbs without fluorescing." :data="predTraces" :export-caveats="cav" :filename="'mblfplus-' + pd.id + '-absorbance-predicted'" flat><PlotlyChart :data="predTraces" :layout="absLayout" :height="300"/></ChartCard>
          <ChartCard v-if="residTraces.length" title="Residual: measured minus predicted" :data="residTraces" :export-caveats="cav" :filename="'mblfplus-' + pd.id + '-absorbance-residual'" flat><PlotlyChart :data="residTraces" :layout="residLayout" :height="230"/></ChartCard>
        </template>
        <template v-else>
          <div class="row wrap" style="align-items:center;gap:8px"><b class="small">EEM predicted from the absorbance</b><span class="grow"></span><Seg v-model="pick" :options="pics" small data-mblfplus-predict-pic/></div>
          <EEMView v-if="eemZ" :ex="ax.ex" :em="ax.em" :z="eemZ" :kind="pick === 'residual' ? 'diverging' : 'sequential'" :height="380" marginals="none" :units="ax.units" :export-name="'mblfplus-' + pd.id + '-eem-predicted-' + pick" :caveats="cav" data-mblfplus-predicted-eem/>
          <p class="fp-note">The absorbance fixes the scores of the classes only as far as their absorbance spectra differ, so the band of the predicted EEM is usually wide. A measured EEM far outside it can point to quenching, an inner-filter effect or a fluorophore the classes do not describe.</p>
        </template>
      </div>
    </template>
  </div>`,
};

export const PlusStepPredict = {
  name: 'PlusStepPredict',
  components: { Tabs, FpcaFrame, FpcaExplain, PlusGate, PlusStaleNote, PlusPredictOne, PlusLeftOut },
  setup() {
    const ready = computed(() => !!(P.res && P.rid && P.resRid === P.rid));
    const TABS = [{ id: 'one', label: 'One measurement from the other', icon: 'exchange' }, { id: 'leftout', label: 'Samples not in the fit', icon: 'users-alt' }];
    return { P, ready, TABS,
      DOES: 'Uses the fitted model on samples. A sample of the fit: one of its measurements predicted from the other one, with a 90 % band, against the measured one. A sample of the project that is not in the fit: its class scores and how typical it is, computed as a saved model would for new samples.',
      CHECK: 'Whether the measured spectrum lies inside the band. A sample far outside it, or called outside among the samples not in the fit, is not described by the classes: look at it before trusting its scores.' };
  },
  template: `
  <FpcaFrame :n="7">
    <PlusGate/>
    <template v-if="ready">
      <FpcaExplain :does="DOES" :check="CHECK"/>
      <PlusStaleNote/>
      <Tabs v-model="P.tab7" :tabs="TABS" data-mblfplus-predict-tabs/>
      <PlusPredictOne v-if="P.tab7 === 'one'"/>
      <PlusLeftOut v-else/>
    </template>
  </FpcaFrame>`,
};
