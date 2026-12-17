// Steps 1 to 3 of the page Non-negative latent classes, in FluoViz's step frame (FpcaFrame: the title, "What this step does and what to check", the problems, Back / Next):
//   1 · What to model: the measurements (the EEM always; the absorbance, and the samples that lack it), the covariates (numbers and categories), what will be left out and why;
//   2 · Domain: the part of the EEM and of the absorbance the model sees, the grid of points taken (POST /domain: the picture, the points against the limit of the basis);
//   3 · Basis: Gaussian process on the grid or tensor product, its length-scales and size, whether it resolves the data (POST /check), the first basis functions (POST /basis-preview).
// The model, the sampler and the scan are step 4 (PlusModel.js); the engine and the fit step 5 (PlusFit.js).
import { computed, watch, onMounted } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Field, NumField, Switch, Callout } from '/static/js/components/Common.js';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';
import { FpcaExplain } from '/static/js/components/FpcaCommon.js';
import { EEMView } from '/static/js/components/EEMView.js';
import { PlotlyChart, ChartCard } from '/static/js/plot.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { prefs } from '/static/js/prefs.js';
import { transposeRows } from '/static/js/eem.js';
import { go } from '/static/js/router.js';
import { debounce } from '/static/js/util.js';
import { toast } from '/static/js/store.js';
import { P, domainKey, stepProblems } from './PlusState.js';
import { runCheck, currentCheckKey, loadDomain, loadPreview, currentPreviewKey, useRecommendedAndGo } from './PlusActions.js';
import { PlusStat, PlusSection, nTxt, pct, num, plural, img, arr, listWords } from './PlusCommon.js';
import { PlusCategoryPicker } from './PlusCategories.js';
import { PlusBasisChoice } from './PlusBasisChoice.js';
import { PlusBasisSettings, PlusBasisChosen } from './PlusBasisKernel.js';
import { PlusPointsControl, PlusPointsViews, timeWords } from './PlusPoints.js';

const MODE_NICE = { fluorescence: 'Fluorescence (EEM)', absorbance: 'Absorbance' };
const KERNEL_NICE = { se: 'Squared exponential', matern52: 'Matern 5/2', matern32: 'Matern 3/2', exp: 'Exponential' };

/** The answer of POST /check for the current settings (null while it is being made or when the settings changed since). */
export function useCheck() {
  const fresh = computed(() => P.check.key === currentCheckKey());
  const ans = computed(() => (fresh.value ? P.check.ans : null));
  const soon = debounce(() => runCheck(), 700);
  watch(() => [currentCheckKey(), !!P.defaults], () => soon(), { immediate: true });
  return { fresh, ans };
}

/** Put a group of settings back to the defaults of the server (`what`: keys of P.set filled from /defaults). */
export function resetGroups(what) {
  const d = P.defaults;
  if (!d) return;
  for (const g of what) {
    if (g === 'noise_priors') {
      for (const [m, keys] of Object.entries(d.noise_priors || {})) for (const [k, v] of Object.entries(keys)) P.set.noise_priors[m][k] = typeof v.default === 'number' ? Number(v.default.toPrecision(4)) : v.default;
    } else for (const [k, v] of Object.entries(d[g] || {})) P.set[g][k] = v.default;
    if (g === 'basis') for (const extra of ['basis_choices', 'basis_counts']) for (const [k, v] of Object.entries(d[extra] || {})) P.set.basis[k] = v.default;
  }
}

// ---------------------------------------------------------------- 1 · What to model
export const PlusStepWhat = {
  name: 'PlusStepWhat',
  components: { Icon, Switch, Callout, FpcaFrame, FpcaExplain, PlusSection, PlusCategoryPicker, PlusStat },
  setup() {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const hasAbs = computed(() => !!(d.value && d.value.absorbance && d.value.absorbance.available));
    const toggleCov = (k) => { const a = s.value.covariates, i = a.indexOf(k); if (i >= 0) a.splice(i, 1); else a.push(k); };
    const { fresh, ans } = useCheck();
    const labels = computed(() => (ans.value && ans.value.covariates ? ans.value.covariates.labels : []));
    const lacking = computed(() => (ans.value ? (ans.value.lacking || []).map((x) => x[0]) : []));
    const combo = computed(() => {
      const m = ['the EEMs'];
      if (s.value.absorbance) m.push('the absorbance spectra');
      const nc = s.value.covariates.length;
      return `${listWords(m)}${nc ? `, with ${plural(nc, 'covariate')} shifting the scores of the classes` : ', without covariates'}.`;
    });
    return { P, s, d, hasAbs, toggleCov, fresh, ans, labels, lacking, combo, nTxt, plural, recommend: useRecommendedAndGo,
      DOES: 'You choose what the classes describe. Every sample is a sum of a few non-negative classes, each with a score. The EEMs are always modelled; with the absorbance spectra every class also has an absorbance spectrum, driven by the same scores, so the two measurements inform each other. Covariates (metadata) shift the scores: they explain, they are not explained.',
      CHECK: 'That the samples used are the ones you expect, and that the samples left out are left out for a reason you accept (no absorbance spectrum, a covariate missing). With fewer than 10 samples the classes are hardly identified.' };
  },
  template: `
  <FpcaFrame :n="1">
    <template #head><button type="button" class="btn sm" :disabled="!d || !d.recommended" data-mblfplus-recommended @click="recommend" title="MvtBLF+ with 2 classes, the absorbance when the project has it, a quick look, no covariates; then step 5"><Icon name="star" size="15"/>Use the recommended settings</button></template>
    <FpcaExplain :does="DOES" :check="CHECK"/>
    <div class="fp-two fp-two-ctl">
      <div class="col gap-12">
        <div class="card flat" data-mblfplus-what>
          <div class="card-head"><h3>Measurements</h3></div>
          <div class="card-body col gap-12">
            <p class="fp-note"><b>Fluorescence (EEMs).</b> Always modelled, on the raw scale of the project (scatter removed as on the Corrections page, no pre-treatment): a class adds light, it never takes it away.</p>
            <Switch v-model="s.absorbance" :disabled="!hasAbs" label="Use the absorbance spectra" data-mblfplus-absorbance/>
            <p class="fp-note" v-if="!hasAbs">No included sample has an absorbance spectrum: the model uses the EEMs alone.</p>
            <template v-else-if="s.absorbance">
              <p class="fp-note">{{ nTxt(d.absorbance.n) }} of the {{ nTxt(d.n_samples) }} included samples have an absorbance spectrum<template v-if="!s.partial">; only the samples with both measurements are used</template>. Each class then has an absorbance spectrum too, and with BFP (step 4) its excitation spectrum can follow its absorbance (Kasha’s rule).</p>
              <Switch v-if="d.absorbance.n < d.n_samples || s.partial" v-model="s.partial" label="Use samples that lack the absorbance" data-mblfplus-partial/>
              <p class="fp-note" v-if="s.partial">The samples without an absorbance spectrum are fitted with their absorbance missing: they inform the classes through their EEM, and their scores come from the EEM alone (the scores of dark classes from the correlation between the classes), with wider intervals.</p>
            </template>
          </div>
        </div>
        <div class="card flat" data-mblfplus-covariates-card>
          <div class="card-head"><h3>Covariates (optional)</h3></div>
          <div class="card-body col gap-12">
            <PlusSection title="Numbers" sentence="Numeric metadata that may shift the scores of the classes. Each effect is reported as the ratio of the scores between the 10th and the 90th percentile of the covariate.">
              <p class="fp-note" v-if="!d || !d.covariates.length">The project has no numeric metadata.</p>
              <div class="mblfplus-covs" v-else>
                <label v-for="c in d.covariates" :key="c.key" class="check" :data-mblfplus-cov="c.key"><input type="checkbox" :checked="s.covariates.includes(c.key)" @change="toggleCov(c.key)"/> {{ c.label }} <span class="muted xs">({{ nTxt(c.n) }} samples)</span></label>
              </div>
            </PlusSection>
            <PlusSection title="Categories" sentence="Metadata with levels (a site, a treatment), coded against a reference level or against the average of the levels.">
              <PlusCategoryPicker v-if="d" :settings="s" :defaults="d"/>
            </PlusSection>
          </div>
        </div>
      </div>
      <div class="col gap-12">
        <div class="card flat" data-mblfplus-leftout-pre>
          <div class="card-head"><h3>The samples of the model</h3></div>
          <div class="card-body col gap-8">
            <p class="fp-note" data-mblfplus-combo><b>This model:</b> {{ combo }}</p>
            <p class="muted small" v-if="!ans && !P.check.error">Reading the samples …</p>
            <Callout kind="critical" v-if="fresh && P.check.error">{{ P.check.error }}</Callout>
            <template v-if="ans">
              <div class="fp-stats">
                <PlusStat label="Samples used" :value="nTxt(ans.n_samples)" :sub="d ? 'of ' + nTxt(d.n_samples) + ' included' : ''" :level="ans.n_samples < 10 ? 'warning' : ''" data-mblfplus-what-n/>
                <PlusStat label="Left out" :value="nTxt(ans.dropped.length)" :sub="ans.dropped.length ? 'see the list below' : 'every included sample is used'"/>
                <PlusStat v-if="lacking.length" label="Without the absorbance" :value="nTxt(lacking.length)" sub="used with the EEM alone"/>
              </div>
              <p class="small" v-if="labels.length">Covariates: {{ labels.join(', ') }}</p>
              <div class="table-wrap" v-if="ans.dropped.length" style="max-height:260px"><table class="table" data-mblfplus-dropped-table>
                <thead><tr><th>Sample left out</th><th>Why</th></tr></thead>
                <tbody><tr v-for="x in ans.dropped" :key="x[0]" :data-mblfplus-dropped-row="x[0]"><td>{{ x[0] }}</td><td class="small">{{ x[1] }}</td></tr></tbody>
              </table></div>
              <p class="fp-note" v-if="ans.dropped.length">Samples excluded on the Samples page are not listed: they are not in the analysis at all. The samples left out here are scored against the fit in step 7.</p>
              <Callout kind="warning" v-if="ans.n_samples < 10">Only {{ ans.n_samples }} samples have what the model needs: with fewer than 10 the classes are hardly identified.</Callout>
            </template>
          </div>
        </div>
      </div>
    </div>
  </FpcaFrame>`,
};

// ---------------------------------------------------------------- 2 · Domain
export const PlusStepDomain = {
  name: 'PlusStepDomain',
  components: { Icon, Field, NumField, Switch, Callout, FpcaFrame, FpcaExplain, PlusSection, PlusStat, EEMView, PlotlyChart, ChartCard, PlusPointsControl, PlusPointsViews },
  setup() {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const soon = debounce(() => loadDomain(), 400);
    watch(() => [domainKey(), !!P.defaults], () => soon(), { immediate: true });
    const fresh = computed(() => P.domain.key === domainKey());
    const dm = computed(() => (fresh.value || P.domain.busy ? P.domain.ans : null));
    const ab = computed(() => (dm.value ? dm.value.absorbance : null));
    // switching a range on starts from the whole axis
    const fill = (on, lo, hi, full) => { if (on && (s.value[lo] === null || s.value[hi] === null) && full) { s.value[lo] = full[0]; s.value[hi] = full[1]; } };
    watch(() => s.value.emRange, (v) => fill(v, 'em_lo', 'em_hi', dm.value && dm.value.em_full));
    watch(() => s.value.exRange, (v) => fill(v, 'ex_lo', 'ex_hi', dm.value && dm.value.ex_full));
    watch(() => s.value.absRange, (v) => fill(v, 'abs_lo', 'abs_hi', ab.value && ab.value.range));
    const axes = computed(() => (dm.value ? { em: arr(dm.value.em), ex: arr(dm.value.ex) } : null));
    const pointsTraces = computed(() => {
      themeState.version;
      const m = dm.value, a = axes.value;
      if (!m || !a) return [];
      const t = tokens(), z = img(m.state), [nex, nem] = z.shape, rows = new Array(nex), tp = !!prefs.eemTranspose;
      for (let i = 0; i < nex; i++) rows[i] = Array.from(z.subarray(i * nem, (i + 1) * nem));
      const grey = withAlpha(t.text3, t.dark ? 0.34 : 0.42), pale = withAlpha(t.series[0], 0.22);
      return [{ type: 'heatmap', x: tp ? a.ex : a.em, y: tp ? a.em : a.ex, z: tp ? transposeRows(rows) : rows, zmin: 0, zmax: 2, showscale: false, xgap: 0, ygap: 0, zsmooth: false,
        colorscale: [[0, grey], [0.33, grey], [0.33, pale], [0.67, pale], [0.67, t.series[0]], [1, t.series[0]]],
        hovertemplate: (tp ? 'Excitation %{x:.0f} nm · emission %{y:.0f} nm' : 'Emission %{x:.0f} nm · excitation %{y:.0f} nm') + '<br>%{z:d} (0 not in the domain, 1 not taken, 2 a point of the model)<extra></extra>', name: '' }];
    });
    const pointsLayout = computed(() => ({ height: 360, margin: { l: 56, r: 12, t: 8, b: 48 }, xaxis: { title: { text: prefs.eemTranspose ? 'Excitation wavelength (nm)' : 'Emission wavelength (nm)' } }, yaxis: { title: { text: prefs.eemTranspose ? 'Emission wavelength (nm)' : 'Excitation wavelength (nm)' } } }));
    const pointsTable = computed(() => {
      const m = dm.value, a = axes.value;
      if (!m || !a) return null;
      const z = img(m.state), [nex, nem] = z.shape, rows = [];
      for (let i = 0; i < nex; i++) for (let j = 0; j < nem; j++) rows.push([a.ex[i], a.em[j], z[i * nem + j]]);
      return { columns: ['excitation (nm)', 'emission (nm)', 'state (0 not in the domain, 1 not taken, 2 a point of the model)'], rows };
    });
    const absTraces = computed(() => {
      themeState.version;
      const A = ab.value;
      if (!A) return [];
      const t = tokens(), wl = arr(A.wl), mean = arr(A.mean), kept = arr(A.kept);
      const at = new Map(wl.map((w, i) => [w, mean[i]]));
      return [{ x: wl, y: mean, type: 'scatter', mode: 'lines', name: 'Mean spectrum of the included samples', line: { width: 1.5, color: withAlpha(t.text, 0.55) } },
        { x: kept, y: kept.map((w) => at.get(w) ?? null), type: 'scatter', mode: 'markers', name: 'Wavelengths taken', marker: { size: 6, color: t.series[0] } }];
    });
    const absLayout = computed(() => ({ xaxis: { title: { text: 'Wavelength (nm)' } }, yaxis: { title: { text: 'absorbance' }, rangemode: 'tozero' }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.3, yanchor: 'top' },
      shapes: ab.value ? [{ type: 'rect', xref: 'x', yref: 'paper', x0: ab.value.range[0], x1: ab.value.range[1], y0: 0, y1: 1, line: { width: 0 }, fillcolor: withAlpha(tokens().series[0], 0.08) }] : [] }));
    const meanImg = computed(() => (dm.value ? img(dm.value.mean) : null));
    const over = computed(() => !!(dm.value && dm.value.n_points > dm.value.limit));
    const share = computed(() => (dm.value ? Math.min(1, dm.value.n_points / dm.value.limit) : 0));
    const reset = () => {
      const g = (P.defaults && P.defaults.grid) || {};
      for (const [k, v] of Object.entries(g)) s.value.grid[k] = v.default;
      Object.assign(s.value.points, (P.defaults && P.defaults.points && P.defaults.points.defaults) || { eem: 'auto', abs: 'auto', eem_share: 0.25, abs_share: 0.5 });
      Object.assign(s.value, { emRange: false, exRange: false, absRange: false, min_coverage: 0.5 });
      toast('The domain is back to the defaults: the whole EEM, the points taken automatically, a minimum coverage of 0.5.', 'info', '', 3500);
    };
    // the time of a fit with these points and the classes and sampler of steps 4 (rough; POST /domain `cost`)
    const time = computed(() => (dm.value ? timeWords(dm.value.cost, dm.value.n_samples) : null));
    const problems = computed(() => stepProblems(2));
    return { P, s, d, dm, ab, fresh, axes, pointsTraces, pointsLayout, pointsTable, absTraces, absLayout, meanImg, over, share, reset, problems, go, nTxt, pct, num, plural, time,
      DOES: 'Chooses the part of the EEM and of the absorbance spectra the model sees, and the points it takes. The pixels measured in too few samples (the scatter bands, the regions cut out on the Corrections page) are not data and stay out of the domain. Inside it the model takes all the data, or a share of them that you choose: evenly spread, or closer where the samples bend, so that every sample could be redrawn from the kept points with the smallest error. Automatic takes all the data when they are not too many. The spacing follows from the share; points are taken, never averaged (an average of several pixels has less noise than one pixel, and the measurement-error model is made for single pixels).',
      CHECK: 'That the points cover the peaks you care about and that the grey area is what should be removed, and how long a fit may take. A fit takes time in proportion to the values it sees (samples times points), so all the data can be slow: the page says how slow, from the earlier fits of the project when there are any. The points are also counted against the limit of the basis of step 3 (2500 with the Gaussian process on the grid, 8000 with the tensor product).' };
  },
  template: `
  <FpcaFrame :n="2">
    <FpcaExplain :does="DOES" :check="CHECK"/>
    <div class="fp-two fp-two-ctl" data-mblfplus-domain>
      <div class="col gap-12">
        <div class="card flat">
          <div class="card-head"><h3>Fluorescence (EEM)</h3></div>
          <div class="card-body col gap-12">
            <Switch v-model="s.emRange" label="Limit the emission range" data-mblfplus-em-range/>
            <div class="pair" v-if="s.emRange"><Field label="From (nm)"><NumField v-model="s.em_lo" small data-mblfplus-em-lo/></Field><Field label="To (nm)"><NumField v-model="s.em_hi" small data-mblfplus-em-hi/></Field></div>
            <Switch v-model="s.exRange" label="Limit the excitation range" data-mblfplus-ex-range/>
            <div class="pair" v-if="s.exRange"><Field label="From (nm)"><NumField v-model="s.ex_lo" small data-mblfplus-ex-lo/></Field><Field label="To (nm)"><NumField v-model="s.ex_hi" small data-mblfplus-ex-hi/></Field></div>
            <Field label="Minimum coverage of a pixel" help="The share of the samples in which a pixel must be observed for it to belong to the domain, as on the Functional PCA page. A pixel that fewer samples have is left out for every sample." hint="Between 0.05 and 1. Default 0.5.">
              <NumField v-model="s.min_coverage" :min="0.05" :max="1" :step="0.05" small data-mblfplus-coverage/></Field>
            <PlusPointsControl which="eem"/>
          </div>
        </div>
        <div class="card flat" v-if="s.absorbance">
          <div class="card-head"><h3>Absorbance</h3></div>
          <div class="card-body col gap-12">
            <Switch v-model="s.absRange" label="Limit the range of the absorbance (otherwise the excitation range)" data-mblfplus-absrange/>
            <div class="pair" v-if="s.absRange"><Field label="From (nm)"><NumField v-model="s.abs_lo" small data-mblfplus-abs-lo/></Field><Field label="To (nm)"><NumField v-model="s.abs_hi" small data-mblfplus-abs-hi/></Field></div>
            <p class="fp-note" v-else>The absorbance is taken over the excitation range of the EEM, where BFP links the excitation spectra to it. The spectra are cleaned as on the Corrections page.</p>
            <PlusPointsControl which="abs"/>
          </div>
        </div>
        <div class="row wrap">
          <button type="button" class="btn sm quiet" data-mblfplus-domain-reset @click="reset">The domain back to the defaults</button>
          <button type="button" class="btn sm" @click="go('/corrections')"><Icon name="sliders-v-alt" size="15"/>Change the scatter removal (Corrections)</button>
        </div>
      </div>
      <div class="col gap-12">
        <Callout kind="critical" v-if="P.domain.error" data-mblfplus-domain-error>{{ P.domain.error }}</Callout>
        <p class="muted small" v-else-if="!dm && !problems.length">Reading the EEMs …</p>
        <template v-if="dm">
          <div class="fp-stats" data-mblfplus-domain-stats>
            <PlusStat label="Points of the model" :value="nTxt(dm.n_points)" :sub="'at most ' + nTxt(dm.limit) + (dm.eem_basis === 'tensor' ? ' with the tensor-product basis' : ' with the Gaussian process on the grid')" :level="over ? 'critical' : share > 0.8 ? 'warning' : ''" data-mblfplus-points/>
            <PlusStat label="Wavelengths taken" :value="dm.n_em + ' × ' + dm.n_ex" sub="emission × excitation"/>
            <PlusStat label="Pixels in the domain" :value="nTxt(dm.n_domain)" :sub="'of ' + nTxt(dm.n_pixels_grid) + ' of the instrument’s grid'"/>
            <PlusStat v-if="ab && s.absorbance" label="Absorbance wavelengths" :value="nTxt(ab.n_kept)" :sub="num(ab.range[0], 4) + ' to ' + num(ab.range[1], 4) + ' nm'" :level="ab.problem ? 'critical' : ''" data-mblfplus-abs-points/>
            <PlusStat v-if="time" label="A fit may take" :value="time.text.split(' (')[0]" :sub="nTxt(dm.cost.values) + ' values (samples × points), ' + (dm.cost.basis_known ? '' : 'the basis at its largest size, ') + (dm.cost.calibration.source === 'project' ? 'from this project' : 'rough')" :level="time.level" data-mblfplus-time/>
          </div>
          <Callout :kind="time.level === 'critical' ? 'critical' : 'warning'" v-if="time && time.level" data-mblfplus-time-warning>A fit with these points may take {{ time.text }}{{ time.level === 'critical' ? ': longer than is reasonable on most computers' : '' }}. A share of the points (where the samples bend) keeps most of what matters at a fraction of the time; the quick preset of step 4 is quicker still. Nothing stops you from fitting all the data if you can wait.</Callout>
          <div class="mblfplus-meter" :class="{ over }" :title="nTxt(dm.n_points) + ' of at most ' + nTxt(dm.limit) + ' points'"><span :style="{ width: (100 * share).toFixed(1) + '%' }"></span></div>
          <p class="small muted">The EEMs of the project: emission {{ num(dm.em_full[0], 4) }} to {{ num(dm.em_full[1], 4) }} nm every {{ num(dm.em_step, 3) }} nm, excitation {{ num(dm.ex_full[0], 4) }} to {{ num(dm.ex_full[1], 4) }} nm every {{ num(dm.ex_step, 3) }} nm; {{ plural(dm.n_samples, 'included sample') }}.</p>
          <Callout kind="info" v-for="n in dm.notes" :key="n">{{ n }}</Callout>
          <ChartCard title="Points of the model" help="Dark blue: the points the model takes. Pale blue: pixels of the domain that are not taken (outside the ranges, or between the points of the grid). Grey: pixels that are not in the domain (scatter bands, cut-out regions, too few samples)." :table="pointsTable" filename="mblfplus-domain" flat>
            <PlotlyChart :data="pointsTraces" :layout="pointsLayout" :height="360" data-mblfplus-domain-map/>
          </ChartCard>
          <PlusPointsViews/>
          <div class="card flat"><div class="card-head"><h3>Mean EEM of the included samples</h3></div><div class="card-body">
            <EEMView :ex="axes.ex" :em="axes.em" :z="meanImg" :height="340" marginals="none" :units="dm.units" export-name="mblfplus-mean-eem" data-mblfplus-domain-eem/></div></div>
          <ChartCard v-if="ab && s.absorbance" title="Absorbance: the wavelengths taken" help="The mean absorbance spectrum of the included samples (cleaned as on the Corrections page); the dots are the wavelengths the model takes, the shaded band the range." :data="absTraces" filename="mblfplus-domain-absorbance" flat>
            <PlotlyChart :data="absTraces" :layout="absLayout" :height="250" data-mblfplus-domain-abs/>
          </ChartCard>
        </template>
      </div>
    </div>
  </FpcaFrame>`,
};

// ---------------------------------------------------------------- 3 · Basis
/** The basis check of POST /check: per measurement the points, the functions, the length-scales, the prior variance kept and whether the basis resolves the data; the one-click raise. */
export const PlusBasisTable = {
  name: 'PlusBasisTable',
  components: { Callout },
  setup() {
    const { fresh, ans } = useCheck();
    const adequacy = (name) => (ans.value ? (ans.value.adequacy || []).find((a) => a.name === name) : null);
    const resolves = (name) => { const a = adequacy(name); return !a ? '' : !a.informative ? 'no check (too little signal)' : a.adequate ? 'resolves the data' : 'too smooth for the data'; };
    const apply = (sg) => {
      P.set.basis[sg.key] = sg.value;
      toast(/^energy/.test(sg.key) ? `The basis now leaves out at most ${Number((100 * (1 - sg.value)).toPrecision(2))} % of the prior variance. More functions make a fit slower.`
        : `The largest number of basis functions is now ${sg.value}. A fit takes longer with more functions.`, 'info', '', 4000);
    };
    const why = (sg) => (/^energy/.test(sg.key) ? 'What the basis leaves out is larger than the noise the data show.' : 'The basis stopped at its largest number of functions before it kept the share of the prior variance asked for.');
    return { P, fresh, ans, adequacy, resolves, apply, why, MODE_NICE, KERNEL_NICE, nTxt, pct, num };
  },
  template: `
  <div class="col gap-8" data-mblfplus-basis-check>
    <p class="muted small" v-if="!ans && !(fresh && P.check.error)">Building the grid and the bases …</p>
    <Callout kind="critical" v-if="fresh && P.check.error" data-mblfplus-check-error>{{ P.check.error }}</Callout>
    <template v-if="ans">
      <div class="table-wrap"><table class="table" data-mblfplus-check-table>
        <thead><tr><th>Measurement</th><th>Points</th><th>Basis functions</th><th>Kernel</th><th>Length-scales (nm)</th><th>Prior variance kept</th><th>Residual / expected</th><th>Resolves the data</th></tr></thead>
        <tbody><tr v-for="m in ans.modes" :key="m.name" :data-mode="m.name">
          <td>{{ MODE_NICE[m.name] || m.name }}</td><td>{{ nTxt(m.n_points) }}</td><td>{{ m.n_basis }}<span v-if="m.at_cap" class="muted"> (the largest number)</span></td>
          <td>{{ KERNEL_NICE[(m.choice || {}).kernel || 'se'] }}</td><td>{{ (m.lengthscales || []).map((x) => num(x, 3)).join(' × ') }}</td><td>{{ pct(m.captured, 2) }}</td>
          <td>{{ adequacy(m.name) ? num(adequacy(m.name).ratio, 3) + ' / ' + num(adequacy(m.name).expected, 3) : '–' }}</td>
          <td :class="adequacy(m.name) && adequacy(m.name).informative ? (adequacy(m.name).adequate ? 'ok' : 'warn') : ''" :data-mblfplus-resolves="m.name">{{ resolves(m.name) || '–' }}</td></tr></tbody>
      </table></div>
      <Callout kind="warning" v-for="w in ans.warnings" :key="w" data-mblfplus-check-warning>{{ w }}</Callout>
      <div class="row wrap" v-for="sg in ans.suggest || []" :key="sg.key" style="align-items:center;gap:8px" data-mblfplus-suggest>
        <span class="small">{{ why(sg) }}</span>
        <button type="button" class="btn sm" style="white-space:normal;height:auto;text-align:left;max-width:100%" :data-mblfplus-raise="sg.key" :title="sg.text" @click="apply(sg)">{{ sg.text.replace(/\\.$/, '') }}</button>
      </div>
    </template>
  </div>`,
};

/** The first basis functions of every measurement (POST /basis-preview). */
export const PlusBasisPreview = {
  name: 'PlusBasisPreview',
  components: { Icon, EEMView, PlotlyChart, ChartCard, Callout },
  setup() {
    const N = 6;
    const soon = debounce(() => loadPreview(N), 900);
    watch(() => [currentPreviewKey(N), !!P.defaults], () => soon(), { immediate: true });
    const fresh = computed(() => P.preview.key === currentPreviewKey(N));
    const ans = computed(() => (fresh.value ? P.preview.ans : null));
    const eem = computed(() => (ans.value ? ans.value.modes.find((m) => m.name === 'fluorescence') : null));
    const abs = computed(() => (ans.value ? ans.value.modes.find((m) => m.name === 'absorbance') : null));
    const pics = computed(() => (eem.value ? eem.value.functions.map((f, j) => ({ j, z: img(f), share: eem.value.share[j] })) : []));
    const absTraces = computed(() => {
      themeState.version;
      const a = abs.value;
      if (!a) return [];
      const t = tokens(), x = arr(a.axes[0]);
      return a.functions.map((f, j) => ({ x, y: arr(f), type: 'scatter', mode: 'lines', name: `Function ${j + 1} (${pct(a.share[j], 1)})`, line: { width: 1.8, color: t.series[j % t.series.length] } }));
    });
    const absLayout = { xaxis: { title: { text: 'Wavelength (nm)' } }, yaxis: { title: { text: 'value (prior scale)' }, zeroline: true }, margin: { t: 10, r: 10 }, showlegend: true, legend: { orientation: 'h', y: -0.3, yanchor: 'top' } };
    return { P, ans, fresh, eem, abs, pics, absTraces, absLayout, pct, nTxt };
  },
  template: `
  <div class="col gap-8" data-mblfplus-basis-preview>
    <Callout kind="critical" v-if="fresh && P.preview.error">{{ P.preview.error }}</Callout>
    <p class="muted small" v-else-if="!ans">Drawing the first basis functions …</p>
    <template v-if="eem">
      <p class="fp-note">The first {{ pics.length }} of the {{ eem.n_basis }} functions of the EEM, each scaled by its prior standard deviation (the share of the prior variance it carries is under it). Every class is the exponential of a sum of these functions with its own weights (centred, so that a constant does not change the shape, and scaled by the model's amplitude, whose prior has median 2), and the samples are sums of them as they are; so their smallest details are the finest detail a class or a sample can have.</p>
      <div class="mblfplus-parts" data-mblfplus-basis-eem>
        <div v-for="x in pics" :key="x.j"><div class="xs"><b>Function {{ x.j + 1 }}</b> <span class="muted">{{ pct(x.share, 1) }}</span></div>
          <EEMView :ex="eem.axes[1]" :em="eem.axes[0]" :z="x.z" kind="diverging" compact :height="170" marginals="none"/></div>
      </div>
    </template>
    <ChartCard v-if="abs" title="The first basis functions of the absorbance" :data="absTraces" filename="mblfplus-basis-absorbance" flat><PlotlyChart :data="absTraces" :layout="absLayout" :height="250" data-mblfplus-basis-abs/></ChartCard>
  </div>`,
};

export const PlusStepBasis = {
  name: 'PlusStepBasis',
  components: { Icon, Field, NumField, Callout, FpcaFrame, FpcaExplain, PlusSection, PlusBasisChoice, PlusBasisTable, PlusBasisPreview, PlusBasisSettings, PlusBasisChosen },
  setup() {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const { ans } = useCheck();
    const reset = () => { resetGroups(['basis']); s.value.eem_basis = 'gp'; toast('The basis is back to the defaults: the kernel, its length-scales and the number of functions are chosen from the data again.', 'info', '', 3000); };
    return { s, d, ans, reset,
      DOES: 'Every class is built from smooth building blocks: the eigenfunctions of a Gaussian process, each scaled by its prior standard deviation, the smoothest first. A class is the exponential of a weighted sum of them (its log-shape), divided by its area, so it is non-negative everywhere; the same functions also carry the samples themselves, which the model compares with the data. By default the data choose the basis of each measurement: the kernel (squared exponential, Matern 5/2, Matern 3/2 or exponential) and its length-scales, one per axis, are those under which the logarithms of the measured samples are most likely (each sample up to its size and on the points it has, so cut-out regions and gaps do no harm), and the number of functions is the fewest that leave out at most a share delta of the prior variance of the log-shapes (0.1 %: the expected relative error the truncation makes in a log-shape), raised if needed until the basis resolves the samples down to their measurement error. Each choice can be given instead.',
      CHECK: 'What was chosen, and that the table says the basis resolves the data (what it cannot represent is no larger than the noise the priors expect). A basis too smooth for the narrowest band makes the residual look like proportional noise and inflates the measurement error: shorten the length-scales or allow more functions. When the basis stops at its largest number, the button below the table raises it. A rough kernel or short length-scales need more functions, and more functions make a fit slower. With few samples the choice rests on little: the page then says so and uses the defaults. The views under What the data chose show the choice: the semivariogram curve of the kernel used should follow the dots, the draws should look as smooth as the samples, and the residuals should sit near 1.' };
  },
  template: `
  <FpcaFrame :n="3">
    <FpcaExplain :does="DOES" :check="CHECK"/>
    <div class="fp-two fp-two-ctl" data-mblfplus-basis-step>
      <div class="col gap-12">
        <div class="card flat"><div class="card-head"><h3>Basis of the EEM</h3></div>
          <div class="card-body col gap-12"><PlusBasisChoice :settings="s" :defaults="d"/></div></div>
        <div class="card flat"><div class="card-head"><h3>Kernel, length-scales and size</h3></div>
          <div class="card-body col gap-12">
            <PlusBasisSettings :ans="ans"/>
            <div><button type="button" class="btn sm quiet" data-mblfplus-basis-reset @click="reset">The basis back to the defaults</button></div>
          </div></div>
      </div>
      <div class="col gap-12">
        <div class="card flat"><div class="card-head"><h3>What the data chose</h3></div><div class="card-body"><PlusBasisChosen :ans="ans"/></div></div>
        <div class="card flat"><div class="card-head"><h3>Does the basis resolve the data?</h3></div><div class="card-body"><PlusBasisTable/></div></div>
        <div class="card flat"><div class="card-head"><h3>The first basis functions</h3></div><div class="card-body"><PlusBasisPreview/></div></div>
      </div>
    </div>
  </FpcaFrame>`,
};
