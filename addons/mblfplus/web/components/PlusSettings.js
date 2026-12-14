// The upper half of the page Non-negative latent classes: the settings card, the Stan engine, what the request would do (POST /check) and the fit button with its progress.
import { computed, watch, onMounted } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Seg, Field, NumField, Switch, Callout } from '/static/js/components/Common.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { debounce, fmtDuration } from '/static/js/util.js';
import { P, jobs, KINDS, NOISES, LINKS, PRESETS, PRESET_NOTES, requestBody, settingsIssues, prime } from './PlusState.js';
import { loadEngine, prepareEngine, removeEngine, runCheck, runFit, cancelFit, currentCheckKey } from './PlusActions.js';
import { PlusStat, PlusSection, PlusVerdict, nTxt, pct, num, plural } from './PlusCommon.js';

// ---------------------------------------------------------------- the Stan engine
export const PlusEngineCard = {
  name: 'PlusEngineCard',
  components: { Icon, JobBar, Callout },
  setup() {
    onMounted(() => loadEngine());
    const E = computed(() => P.engine);
    const running = computed(() => jobs.engine.state.running);
    const where = computed(() => (!E.value ? '' : { private: 'This add-on’s own engine.', shared: 'The engine of the add-on Multimodal latent factors is used: nothing was downloaded.', given: 'An engine given by the set-up of this computer is used.' }[E.value.source] || ''));
    return { E, P, running, jobs, where, prepare: prepareEngine, remove: removeEngine, num };
  },
  template: `
  <div class="card flat mblfplus-engine" data-mblfplus-engine :data-state="E ? E.state : 'unknown'">
    <div class="card-head"><h3><Icon name="cog" size="16"/> The Stan engine</h3></div>
    <div class="card-body col gap-8">
      <p class="small" v-if="!E && !P.engineError">Asking the server …</p>
      <template v-if="E">
        <p class="small" :class="{ ok: E.state === 'ready' }" data-mblfplus-engine-message>{{ E.message }}</p>
        <p class="muted xs" v-if="E.state === 'ready' && where">{{ where }}<span v-if="E.size_mb"> It takes {{ num(E.size_mb, 3) }} MB.</span></p>
        <p class="muted xs">The posterior is sampled by Stan (CmdStan), which needs a C++ compiler. They live in a private environment, outside FluoViz’s own. It is prepared once; the first fit of each model then compiles it (about a minute), later fits start at once.</p>
        <div class="row wrap">
          <button type="button" class="btn primary" v-if="E.state === 'missing'" :disabled="running" data-mblfplus-engine-prepare @click="prepare"><Icon name="download-alt" size="16"/>Prepare the Stan engine (about {{ E.download_mb }} MB, once)</button>
          <button type="button" class="btn danger" v-if="running" @click="jobs.engine.cancel()"><Icon name="stop-circle" size="16"/>Cancel</button>
          <button type="button" class="btn quiet sm" v-if="E.state === 'ready' && E.source !== 'given'" data-mblfplus-engine-remove @click="remove">Remove the Stan engine</button>
        </div>
        <JobBar :job="jobs.engine" label="Preparing the Stan engine"/>
        <Callout kind="critical" v-if="E.state === 'unavailable'">{{ E.message }}</Callout>
      </template>
      <Callout kind="warning" v-if="P.engineError" data-mblfplus-engine-error>{{ P.engineError }}</Callout>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- the settings
export const PlusSettingsCard = {
  name: 'PlusSettingsCard',
  components: { Icon, Seg, Field, NumField, Switch, Callout, PlusSection },
  setup() {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const hasAbs = computed(() => !!(d.value && d.value.absorbance && d.value.absorbance.available));
    const presetWords = computed(() => {
      const pr = (d.value && d.value.presets) || {}, v = pr[s.value.preset];
      return v ? `${v.chains} chains of ${v.warmup} warm-up and ${v.draws} kept iterations: ${PRESET_NOTES[s.value.preset]}.` : '';
    });
    const kindWords = computed(() => (d.value && d.value.kinds ? d.value.kinds[s.value.kind] : ''));
    const toggleCov = (k) => { const a = s.value.covariates, i = a.indexOf(k); if (i >= 0) a.splice(i, 1); else a.push(k); };
    const reset = () => prime(P.defaults, true);
    const GRID_LABELS = { em_step: 'Spacing along the emission (nm)', ex_step: 'Spacing along the excitation (nm)', abs_step: 'Spacing of the absorbance (nm)' };
    return { s, d, hasAbs, presetWords, kindWords, toggleCov, reset, KINDS, NOISES, LINKS, PRESETS, GRID_LABELS, nTxt };
  },
  template: `
  <div class="card flat" data-mblfplus-settings>
    <div class="card-head"><h3><Icon name="sliders-v-alt" size="16"/> Settings</h3></div>
    <div class="card-body col gap-12">
      <PlusSection title="Model" :sentence="kindWords">
        <Seg v-model="s.kind" :options="KINDS" data-mblfplus-kind/>
        <p class="fp-note" v-if="s.kind === 'mvtblf_plus'">Each class may take any non-negative shape over the EEM (and, with the absorbance, any non-negative absorbance spectrum). Choose it when the classes need not be one emission spectrum times one excitation spectrum.</p>
        <p class="fp-note" v-else>Each class is one emission spectrum times one excitation spectrum, as in PARAFAC, but with credible bands and the measurement error learned from the data.</p>
      </PlusSection>
      <PlusSection title="Classes">
        <div class="pair">
          <Field label="Fluorescent classes" help="The number of classes seen in the EEM. Too few forces different patterns into one class; too many splits one pattern and widens the feasible set."><NumField v-model="s.K" :min="1" :max="d ? d.max_K : 8" small data-mblfplus-k/></Field>
          <Field v-if="s.absorbance" label="Dark classes" help="Classes that absorb but do not fluoresce: they are seen in the absorbance only."><NumField v-model="s.n_dark" :min="0" :max="d ? d.max_dark : 4" small data-mblfplus-dark/></Field>
        </div>
      </PlusSection>
      <PlusSection title="Absorbance">
        <Switch v-model="s.absorbance" :disabled="!hasAbs" label="Use the absorbance spectra" data-mblfplus-absorbance/>
        <p class="fp-note" v-if="!hasAbs">No included sample has an absorbance spectrum: the model uses the EEMs alone.</p>
        <p class="fp-note" v-else-if="s.absorbance">{{ nTxt(d.absorbance.n) }} included samples have an absorbance spectrum; only the samples with both measurements are used.</p>
        <template v-if="s.kind === 'bfp'">
          <template v-if="s.absorbance">
            <Field label="Excitation and absorbance"><Seg v-model="s.link" :options="LINKS" small data-mblfplus-link/></Field>
            <p class="fp-note" v-if="s.link === 'kasha'">The excitation spectrum of each class is proportional to its absorbance spectrum (Kasha’s rule), so each class gets an apparent quantum yield.</p>
          </template>
          <p class="fp-note" v-else>Without the absorbance the excitation spectra are free.</p>
          <Switch v-model="s.slack" label="Allow a smooth departure from a product (slack)" data-mblfplus-slack/>
        </template>
      </PlusSection>
      <PlusSection title="Measurement error" sentence="How the noise of a measurement depends on its signal. Its numbers are learned from the data, with priors from measured instrument noise.">
        <Seg v-model="s.noise" :options="NOISES" small data-mblfplus-noise/>
      </PlusSection>
      <PlusSection title="Covariates" sentence="Numeric metadata that may shift the scores of the classes. Each effect is reported as the ratio of the scores between the 10th and the 90th percentile of the covariate.">
        <p class="fp-note" v-if="!d || !d.covariates.length">The project has no numeric metadata.</p>
        <div class="mblfplus-covs" v-else>
          <label v-for="c in d.covariates" :key="c.key" class="check" :data-mblfplus-cov="c.key"><input type="checkbox" :checked="s.covariates.includes(c.key)" @change="toggleCov(c.key)"/> {{ c.label }} <span class="muted xs">({{ nTxt(c.n) }} samples)</span></label>
        </div>
      </PlusSection>
      <PlusSection title="Length of the sampling" sentence="Several chains run from different starting points; their agreement is the check of convergence.">
        <Seg v-model="s.preset" :options="s.custom ? PRESETS.map((o) => ({ ...o, disabled: true })) : PRESETS" small data-mblfplus-preset/>
        <p class="fp-note" v-if="!s.custom">{{ presetWords }}</p>
        <p class="fp-note" v-else>Custom: {{ s.chains }} chains of {{ s.warmup }} warm-up and {{ s.draws }} kept iterations (see Advanced).</p>
      </PlusSection>
      <details class="fp-more" data-mblfplus-advanced>
        <summary>Advanced: priors, grid, basis and sampler</summary>
        <div class="col gap-12" style="padding-top:8px">
          <PlusSection title="Priors" sentence="Change them only with a reason, and say so when you report the results.">
            <div class="mblfplus-fields" v-if="d"><Field v-for="(p, k) in d.priors" :key="k" :label="p.label"><NumField v-model="s.priors[k]" :min="p.min" :max="p.max" :step="0.01" small :data-mblfplus-prior="k"/></Field></div>
          </PlusSection>
          <PlusSection title="Grid" sentence="The data are taken at grid points about this far apart, never averaged, so that the measurement error model holds.">
            <div class="mblfplus-fields" v-if="d"><Field v-for="(g, k) in d.grid" :key="k" :label="GRID_LABELS[k] || k"><NumField v-model="s.grid[k]" :min="g.min" :max="g.max" small :data-mblfplus-grid="k"/></Field></div>
            <template v-if="s.absorbance">
              <Switch v-model="s.absRange" label="Limit the range of the absorbance (otherwise the excitation range)" data-mblfplus-absrange/>
              <div class="pair" v-if="s.absRange"><Field label="From (nm)"><NumField v-model="s.abs_lo" small/></Field><Field label="To (nm)"><NumField v-model="s.abs_hi" small/></Field></div>
            </template>
          </PlusSection>
          <PlusSection title="Basis" sentence="Each class is built from smooth basis functions of these length-scales. The check below says whether the basis resolves the data down to the noise.">
            <div class="mblfplus-fields" v-if="d"><Field v-for="(b, k) in d.basis" :key="k" :label="b.label"><NumField v-model="s.basis[k]" :min="b.min" :max="b.max" :step="k === 'energy' ? 0.0001 : 1" small :data-mblfplus-basis="k"/></Field></div>
          </PlusSection>
          <PlusSection title="Sampler">
            <Switch v-model="s.custom" label="Choose the chains and iterations myself" data-mblfplus-custom/>
            <div class="mblfplus-fields" v-if="s.custom">
              <Field label="Chains"><NumField v-model="s.chains" :min="1" :max="8" small data-mblfplus-chains/></Field>
              <Field label="Warm-up iterations"><NumField v-model="s.warmup" :min="50" :max="10000" small data-mblfplus-warmup/></Field>
              <Field label="Kept iterations"><NumField v-model="s.draws" :min="50" :max="10000" small data-mblfplus-draws/></Field>
            </div>
            <div class="mblfplus-fields">
              <Field label="Target acceptance rate" help="adapt_delta: raise it (0.95, 0.99) when the checks report divergent transitions."><NumField v-model="s.adapt_delta" :min="0.6" :max="0.999" :step="0.01" small data-mblfplus-adapt/></Field>
              <Field label="Largest tree depth"><NumField v-model="s.max_treedepth" :min="5" :max="14" small/></Field>
              <Field label="Draws kept in the result"><NumField v-model="s.keep" :min="50" :max="1000" :step="50" small/></Field>
              <Field label="Random seed" help="The same seed and the same settings give the same chains."><NumField v-model="s.seed" :min="0" small data-mblfplus-seed/></Field>
            </div>
            <Field label="Title of the result"><input class="input sm" v-model="s.title" placeholder="(made from the settings)" data-mblfplus-title/></Field>
          </PlusSection>
          <div><button type="button" class="btn sm quiet" @click="reset" data-mblfplus-reset>Priors, grid and basis back to the defaults</button></div>
        </div>
      </details>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- what the request would do
const MODE_NICE = { fluorescence: 'Fluorescence (EEM)', absorbance: 'Absorbance' };
export const PlusCheckCard = {
  name: 'PlusCheckCard',
  components: { Icon, Callout, PlusStat },
  setup() {
    const ck = computed(() => P.check);
    const fresh = computed(() => P.check.key === currentCheckKey());
    const ans = computed(() => (fresh.value ? P.check.ans : null));
    const issues = computed(() => settingsIssues());
    const adequacy = (name) => (ans.value ? (ans.value.adequacy || []).find((a) => a.name === name) : null);
    const resolves = (name) => { const a = adequacy(name); return !a ? '' : !a.informative ? 'no check (too little signal)' : a.adequate ? 'resolves the data' : 'too smooth for the data'; };
    const soon = debounce(() => runCheck(), 700);
    watch(() => [currentCheckKey(), !!P.defaults], () => soon(), { immediate: true });
    const labels = computed(() => (ans.value && ans.value.covariates ? ans.value.covariates.labels : []));
    return { ck, ans, fresh, issues, adequacy, resolves, labels, MODE_NICE, nTxt, pct, num, plural };
  },
  template: `
  <div class="card flat" data-mblfplus-check>
    <div class="card-head"><h3><Icon name="clipboard-notes" size="16"/> What will be fitted</h3></div>
    <div class="card-body col gap-8">
      <Callout kind="warning" v-if="issues.length">{{ issues[0] }}</Callout>
      <p class="muted small" v-else-if="ck.busy || !fresh">Building the grid and the bases …</p>
      <Callout kind="critical" v-if="fresh && ck.error" data-mblfplus-check-error>{{ ck.error }}</Callout>
      <template v-if="ans">
        <div class="fp-stats">
          <PlusStat label="Samples used" :value="nTxt(ans.n_samples)" :sub="ans.dropped.length ? plural(ans.dropped.length, 'sample') + ' left out' : 'none left out'" :level="ans.n_samples < 10 ? 'warning' : ''"/>
          <PlusStat v-for="m in ans.modes" :key="m.name" :label="MODE_NICE[m.name] || m.name" :value="nTxt(m.n_points) + ' points'"
            :sub="m.n_basis + ' basis functions' + (m.at_cap ? ' (the largest number allowed)' : '') + '; ' + resolves(m.name)" :level="adequacy(m.name) && adequacy(m.name).informative && !adequacy(m.name).adequate ? 'warning' : ''"/>
        </div>
        <div class="table-wrap"><table class="table" data-mblfplus-check-table>
          <thead><tr><th>Measurement</th><th>Points</th><th>Basis functions</th><th>Length-scales (nm)</th><th>Prior variance kept</th><th>Residual / expected</th><th>Resolves the data</th></tr></thead>
          <tbody><tr v-for="m in ans.modes" :key="m.name" :data-mode="m.name">
            <td>{{ MODE_NICE[m.name] || m.name }}</td><td>{{ nTxt(m.n_points) }}</td><td>{{ m.n_basis }}<span v-if="m.at_cap" class="muted"> (cap)</span></td>
            <td>{{ (m.lengthscales || []).map((x) => num(x, 3)).join(' × ') }}</td><td>{{ pct(m.captured, 2) }}</td>
            <td>{{ adequacy(m.name) ? num(adequacy(m.name).ratio, 3) + ' / ' + num(adequacy(m.name).expected, 3) : '–' }}</td>
            <td :class="adequacy(m.name) && adequacy(m.name).informative ? (adequacy(m.name).adequate ? 'ok' : 'warn') : ''">{{ resolves(m.name) || '–' }}</td></tr></tbody>
        </table></div>
        <ul class="fp-list small">
          <li v-if="labels.length">Covariates: {{ labels.join(', ') }}</li>
          <li v-for="nt in ans.notes" :key="nt">{{ nt }}</li>
          <li v-if="ans.dropped.length" data-mblfplus-dropped>Left out: {{ ans.dropped.slice(0, 6).map((x) => x[0] + ' (' + x[1] + ')').join('; ') }}<span v-if="ans.dropped.length > 6"> and {{ ans.dropped.length - 6 }} more</span></li>
        </ul>
        <Callout kind="warning" v-for="w in ans.warnings" :key="w" data-mblfplus-check-warning>{{ w }}</Callout>
      </template>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- the fit
export const PlusFitCard = {
  name: 'PlusFitCard',
  components: { Icon, Callout, Switch, JobBar },
  setup() {
    const running = computed(() => jobs.fit.state.running);
    const fresh = computed(() => P.check.key === currentCheckKey());
    const ans = computed(() => (fresh.value ? P.check.ans : null));
    const engineReady = computed(() => !!(P.engine && P.engine.state === 'ready'));
    const issues = computed(() => settingsIssues());
    const few = computed(() => !!(ans.value && ans.value.n_samples < 10));
    const why = computed(() => (running.value ? 'A model is being fitted.' : issues.value.length ? issues.value[0] : !engineReady.value ? 'The Stan engine is not ready.'
      : fresh.value && P.check.error ? 'The settings have a problem (see above).' : !ans.value ? 'The settings are being checked.' : !ans.value.ok_to_fit ? 'Too few samples can be used.'
        : few.value && !P.set.allow_few ? 'Fewer than 10 samples: switch on the option below to fit anyway.' : ''));
    const canRun = computed(() => !why.value);
    const elapsed = computed(() => fmtDuration(jobs.fit.state.elapsed));
    return { P, running, why, canRun, few, jobs, elapsed, run: () => runFit(), cancelFit };
  },
  template: `
  <div class="card flat" data-mblfplus-fit>
    <div class="card-head"><h3><Icon name="play" size="16"/> Fit</h3></div>
    <div class="card-body col gap-8">
      <p class="fp-note">A fit samples the posterior of every class, score and noise parameter with Stan. It takes minutes with the quick look and can take hours with the thorough setting on many samples; the page can be left meanwhile. Cancel stops the sampler and saves nothing.</p>
      <Switch v-if="few || P.set.allow_few" v-model="P.set.allow_few" label="Fit on fewer than 10 samples anyway" data-mblfplus-allow-few/>
      <Callout kind="critical" v-if="P.fitError" data-mblfplus-fit-error>{{ P.fitError }}</Callout>
      <div class="row wrap">
        <button type="button" class="btn primary" data-mblfplus-run :disabled="!canRun" :title="why" @click="run"><Icon name="play" size="16"/>Fit the model</button>
        <span class="muted xs" v-if="why && !running" data-mblfplus-why>{{ why }}</span>
      </div>
      <JobBar :job="jobs.fit" label="Fitting the model"/>
    </div>
  </div>`,
};
