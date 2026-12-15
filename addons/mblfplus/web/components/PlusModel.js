// Step 4 of the page Non-negative latent classes: the model (MvtBLF+ or BFP with its link, slack, deviation h and dark classes), the number of classes, the measurement error
// and its priors, the other priors, the length of the sampling (presets, Advanced) and the leave-one-out; then the card "How many classes, and which model" (PlusScan.js),
// whose "Fit this one" puts a scanned model in these steps and opens step 5.
import { computed, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Seg, Field, NumField, Switch, Callout } from '/static/js/components/Common.js';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';
import { FpcaExplain } from '/static/js/components/FpcaCommon.js';
import { toast } from '/static/js/store.js';
import { P, KINDS, NOISES, LINKS, PRESETS, PRESET_NOTES } from './PlusState.js';
import { PlusSection } from './PlusCommon.js';
import { PlusScanCard } from './PlusScan.js';
import { PlusEngineCard } from './PlusFit.js';
import { resetGroups } from './PlusSteps.js';

export const PlusStepModel = {
  name: 'PlusStepModel',
  components: { Icon, Seg, Field, NumField, Switch, Callout, FpcaFrame, FpcaExplain, PlusSection, PlusScanCard, PlusEngineCard },
  setup() {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const kindWords = computed(() => (d.value && d.value.kinds ? d.value.kinds[s.value.kind] : ''));
    const presetWords = computed(() => {
      const pr = (d.value && d.value.presets) || {}, v = pr[s.value.preset];
      return v ? `${v.chains} chains of ${v.warmup} warm-up and ${v.draws} kept iterations: ${PRESET_NOTES[s.value.preset]}.` : '';
    });
    const NP_MODES = computed(() => (s.value.absorbance ? ['fluorescence', 'absorbance'] : ['fluorescence']));
    const NP_TITLES = { fluorescence: 'Fluorescence', absorbance: 'Absorbance' };
    const npStep = (k) => (k === 'floor_raw' ? 0.00001 : k === 'cv' || k === 'floor_rel' ? 0.001 : 0.01);
    const BFP_SLACK = ['slack_scale', 'slack_n_basis'], BFP_H = ['h_scale', 'h_n_basis'], BFP_LS = ['emission_lengthscale', 'excitation_lengthscale'];
    const canDeviate = computed(() => s.value.kind === 'bfp' && s.value.absorbance && s.value.link === 'kasha');
    watch(canDeviate, (v) => { if (!v) s.value.deviation = false; });
    const resetPriors = () => { resetGroups(['priors', 'noise_priors', 'bfp']); toast('The priors, the priors of the measurement error and the settings of BFP are back to their defaults.', 'info', '', 3500); };
    const engineReady = computed(() => !!(P.engine && P.engine.state === 'ready'));
    return { P, s, d, kindWords, presetWords, NP_MODES, NP_TITLES, npStep, BFP_SLACK, BFP_H, BFP_LS, canDeviate, resetPriors, engineReady, KINDS, NOISES, LINKS, PRESETS,
      DOES: 'Chooses the model and how its posterior is sampled. MvtBLF+ lets every class take any non-negative shape; BFP, a Bayesian PARAFAC, makes every class an emission spectrum times an excitation spectrum. The number of classes is an upper limit: the prior shrinks the size of a class the data do not need, and the results say how many the data use. The measurement error is learned from the data with priors from measured instrument noise. Stan samples the posterior with several chains; their agreement is the check of convergence.',
      CHECK: 'That the model answers your question (one fluorophore per class: BFP with the slack; groups of fluorophores: MvtBLF+), and that the length of the sampling fits your patience: a quick look to try the settings, the standard length before you interpret anything. When you do not know how many classes, the card "How many classes, and which model" below fits several and compares them.' };
  },
  template: `
  <FpcaFrame :n="4">
    <FpcaExplain :does="DOES" :check="CHECK"/>
    <div class="fp-two fp-two-ctl" data-mblfplus-settings>
      <div class="col gap-12">
        <div class="card flat"><div class="card-head"><h3>Model</h3></div>
          <div class="card-body col gap-12">
            <PlusSection title="Which model" :sentence="kindWords">
              <Seg v-model="s.kind" :options="KINDS" data-mblfplus-kind/>
              <p class="fp-note" v-if="s.kind === 'mvtblf_plus'">Each class may take any non-negative shape over the EEM (and, with the absorbance, any non-negative absorbance spectrum). Choose it when the classes need not be one emission spectrum times one excitation spectrum.</p>
              <p class="fp-note" v-else>Each class is one emission spectrum times one excitation spectrum, as in PARAFAC, but with credible bands and the measurement error learned from the data.</p>
            </PlusSection>
            <PlusSection title="Classes">
              <div class="pair">
                <Field label="Fluorescent classes" help="The number of classes seen in the EEM: an upper limit, as the prior shrinks a class the data do not need. Too few forces different patterns into one class; too many splits one pattern and widens the feasible set."><NumField v-model="s.K" :min="1" :max="d ? d.max_K : 8" small data-mblfplus-k/></Field>
                <Field v-if="s.absorbance" label="Dark classes" help="Classes that absorb but do not fluoresce: they are seen in the absorbance only."><NumField v-model="s.n_dark" :min="0" :max="d ? d.max_dark : 4" small data-mblfplus-dark/></Field>
              </div>
              <p class="fp-note" v-if="!s.absorbance">Dark classes need the absorbance (step 1).</p>
            </PlusSection>
            <PlusSection v-if="s.kind === 'bfp'" title="BFP">
              <template v-if="s.absorbance">
                <Field label="Excitation and absorbance"><Seg v-model="s.link" :options="LINKS" small data-mblfplus-link/></Field>
                <p class="fp-note" v-if="s.link === 'kasha'">The excitation spectrum of each class is proportional to its absorbance spectrum (Kasha’s rule), so each class gets an apparent quantum yield.</p>
              </template>
              <p class="fp-note" v-else>Without the absorbance the excitation spectra are free.</p>
              <Switch v-model="s.slack" label="Allow a smooth departure from a product (slack)" data-mblfplus-slack/>
              <p class="fp-note" v-if="s.slack">With the slack, the results say for every class whether it behaves as one fluorophore or as a group of fluorophores.</p>
              <Switch v-if="canDeviate" v-model="s.deviation" label="Allow a deviation from Kasha’s rule (h)" data-mblfplus-deviation/>
              <p class="fp-note" v-if="canDeviate && s.deviation">The absorbance of each class may then differ smoothly from its excitation spectrum; the results show that difference (h) and its size.</p>
              <div class="mblfplus-fields" v-if="d && d.bfp">
                <Field v-for="k in BFP_LS" :key="k" :label="d.bfp[k].label"><NumField v-model="s.bfp[k]" :min="d.bfp[k].min" :max="d.bfp[k].max" nullable placeholder="automatic" small :data-mblfplus-bfp="k"/></Field>
                <template v-if="s.slack"><Field v-for="k in BFP_SLACK" :key="k" :label="d.bfp[k].label"><NumField v-model="s.bfp[k]" :min="d.bfp[k].min" :max="d.bfp[k].max" :step="d.bfp[k].whole ? 1 : 0.01" small :data-mblfplus-bfp="k"/></Field></template>
                <template v-if="s.deviation"><Field v-for="k in BFP_H" :key="k" :label="d.bfp[k].label"><NumField v-model="s.bfp[k]" :min="d.bfp[k].min" :max="d.bfp[k].max" :step="d.bfp[k].whole ? 1 : 0.01" small :data-mblfplus-bfp="k"/></Field></template>
              </div>
            </PlusSection>
          </div></div>
        <div class="card flat"><div class="card-head"><h3>Measurement error</h3></div>
          <div class="card-body col gap-12">
            <p class="fp-note">How the noise of a measurement depends on its signal. Its numbers are learned from the data, with priors from measured instrument noise.</p>
            <Seg v-model="s.noise" :options="NOISES" small data-mblfplus-noise/>
            <details class="fp-more" v-if="s.noise === 'smooth_max'" data-mblfplus-noise-fold><summary>Priors of the measurement error</summary>
              <div class="col gap-12" style="padding-top:8px">
                <p class="fp-note">Log-normal priors of the floor, the coefficient of variation and the sharpness of each measurement: a median and a spread on the log scale. The defaults come from measured instrument noise; set them from your own instrument when you know it.</p>
                <template v-if="d && d.noise_priors">
                  <div v-for="m in NP_MODES" :key="m" class="col gap-8" :data-mblfplus-noise-priors="m">
                    <b class="small">{{ NP_TITLES[m] }}</b>
                    <div class="mblfplus-fields"><Field v-for="(p, k) in d.noise_priors[m]" :key="k" :label="p.label"><NumField v-model="s.noise_priors[m][k]" :min="p.min" :max="p.max" :step="npStep(k)" small :data-mblfplus-noise-prior="m + ':' + k"/></Field></div>
                  </div>
                </template>
              </div>
            </details>
          </div></div>
        <div class="card flat"><div class="card-head"><h3>Other priors</h3></div>
          <div class="card-body col gap-12">
            <details class="fp-more" data-mblfplus-priors-fold><summary>The priors of the scores, the sizes and the covariate effects</summary>
              <div class="col gap-12" style="padding-top:8px">
                <p class="fp-note">Change them only with a reason, and say so when you report the results.</p>
                <div class="mblfplus-fields" v-if="d"><Field v-for="(p, k) in d.priors" :key="k" :label="p.label"><NumField v-model="s.priors[k]" :min="p.min" :max="p.max" :step="0.01" small :data-mblfplus-prior="k"/></Field></div>
              </div>
            </details>
            <div><button type="button" class="btn sm quiet" @click="resetPriors" data-mblfplus-reset>Back to the defaults</button></div>
          </div></div>
      </div>
      <div class="col gap-12">
        <div class="card flat"><div class="card-head"><h3>Length of the sampling</h3></div>
          <div class="card-body col gap-12">
            <p class="fp-note">Several chains run from different starting points; their agreement is the check of convergence.</p>
            <Seg v-model="s.preset" :options="s.custom ? PRESETS.map((o) => ({ ...o, disabled: true })) : PRESETS" small data-mblfplus-preset/>
            <p class="fp-note" v-if="!s.custom">{{ presetWords }}</p>
            <p class="fp-note" v-else>Custom: {{ s.chains }} chains of {{ s.warmup }} warm-up and {{ s.draws }} kept iterations (see Advanced).</p>
            <details class="fp-more" data-mblfplus-advanced><summary>Advanced</summary>
              <div class="col gap-12" style="padding-top:8px">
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
                </div>
              </div>
            </details>
            <Switch v-model="s.loo" label="Compute the leave-one-out (how well the model predicts every sample left out)" data-mblfplus-loo/>
            <p class="fp-note" v-if="s.loo">After sampling, every sample is held out in turn: the results list the samples the model finds most surprising and publish how typical each is. It adds about 1 % to the time of a quick fit.</p>
            <p class="fp-note" v-else>Without it the samples are ranked by their misfit, which is in-sample.</p>
          </div></div>
      </div>
    </div>
    <PlusEngineCard v-if="!engineReady"/>
    <PlusScanCard/>
  </FpcaFrame>`,
};
