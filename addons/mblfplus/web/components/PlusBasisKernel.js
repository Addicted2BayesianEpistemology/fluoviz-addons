// The Gaussian-process basis chosen from the data (1.2.0): per measurement the kernel (chosen among FluoViz's candidates by the marginal likelihood, or given), the
// length-scales (fitted, or given) and the number of functions (the truncation rule: the fewest that leave out at most delta of the prior variance, or given).
// `PlusBasisSettings` sets `settings.basis` {kernel, abs_kernel, lengths, abs_lengths, n_basis, n_basis_abs, em/ex/abs_lengthscale, energy, max_basis, max_basis_abs}
// from GET /defaults `basis`, `basis_choices`, `basis_counts`; `PlusBasisChosen` shows what POST /check chose (`modes[].choice`, `chosen[].text`) with the candidates and
// a button that keeps the chosen values as given ones.
import { computed } from 'vue';
import { Field, NumField, Seg } from '/static/js/components/Common.js';
import { toast } from '/static/js/store.js';
import { P } from './PlusState.js';
import { num, pct } from './PlusCommon.js';
import { PlusBasisViews } from './PlusBasisViews.js';

const MODES = {
  fluorescence: { title: 'Fluorescence (EEM)', kernel: 'kernel', lengths: 'lengths', count: 'n_basis', cap: 'max_basis', energy: 'energy', ls: ['em_lengthscale', 'ex_lengthscale'] },
  absorbance: { title: 'Absorbance', kernel: 'abs_kernel', lengths: 'abs_lengths', count: 'n_basis_abs', cap: 'max_basis_abs', energy: 'energy_abs', ls: ['abs_lengthscale'] },
};
const SHORT = { se: 'Squared exponential', matern52: 'Matern 5/2', matern32: 'Matern 3/2', exp: 'Exponential' };
const SOURCE = { chosen: 'chosen from the data', given: 'given', default: 'the default (too few samples)', fitted: 'fitted to the data' };
const NSOURCE = { rule: 'by the truncation rule', cap: 'stopped at the largest number', given: 'given', samples: 'raised so that the basis resolves the samples' };

/** The choice POST /check made for a measurement (or null while it is not known). */
function modeChoice(ans, name) {
  const m = ans && (ans.modes || []).find((x) => x.name === name);
  return m && m.choice && m.choice.kernel ? { ...m.choice, n_basis: m.n_basis } : null;
}

/** Keep the values chosen for a measurement as given ones (the kernel, the length-scales and the number of functions), so that they stay when the data change. */
export function keepChosen(name, ch) {
  const M = MODES[name], b = P.set.basis;
  if (!M || !ch) return;
  b[M.kernel] = ch.kernel;
  b[M.lengths] = 'given';
  M.ls.forEach((k, a) => { b[k] = Number(Number(ch.lengths[a]).toPrecision(4)); });
  b[M.count] = ch.n_basis;
  toast(`The ${name === 'fluorescence' ? 'EEM' : 'absorbance'} keeps the ${SHORT[ch.kernel] || ch.kernel} kernel, its length-scales and ${ch.n_basis} functions as given values.`, 'info', '', 4000);
}

export const PlusBasisSettings = {
  name: 'PlusBasisSettings',
  components: { Field, NumField, Seg },
  props: { ans: { type: Object, default: null } },
  setup(props) {
    const s = computed(() => P.set);
    const d = computed(() => P.defaults);
    const modes = computed(() => Object.entries(MODES).filter(([n]) => n === 'fluorescence' || s.value.absorbance).map(([n, M]) => ({ name: n, ...M })));
    const kernelOptions = computed(() => ((d.value && d.value.basis_choices && d.value.basis_choices.kernel.options) || [{ value: 'auto', label: 'Chosen from the data' }]));
    const lengthOptions = [{ value: 'auto', label: 'Fitted to the data' }, { value: 'given', label: 'Given' }];
    const countOptions = [{ value: 'rule', label: 'By the truncation rule' }, { value: 'given', label: 'Given' }];
    const countMode = (M) => (s.value.basis[M.count] === null || s.value.basis[M.count] === undefined ? 'rule' : 'given');
    const setCount = (M, v) => {
      if (v === 'rule') { s.value.basis[M.count] = null; return; }
      const ch = modeChoice(props.ans || P.check.ans, M.name);                    // (the last answer while a new check is on its way)
      s.value.basis[M.count] = ch ? ch.n_basis : Math.min(20, s.value.basis[M.cap] || 20);
    };
    const setLengths = (M, v) => {
      const ch = modeChoice(props.ans || P.check.ans, M.name);
      if (v === 'given' && ch && ch.lengths_source === 'fitted') M.ls.forEach((k, a) => { s.value.basis[k] = Number(Number(ch.lengths[a]).toPrecision(4)); });
      s.value.basis[M.lengths] = v;
    };
    const lab = (k) => (d.value && d.value.basis[k] ? d.value.basis[k].label.replace(/ \(nm; used when the length-scales are given\)/, ' (nm)') : k);
    const rng = (k) => (d.value && d.value.basis[k]) || { min: 0, max: 1e9 };
    const cnt = (k) => (d.value && d.value.basis_counts && d.value.basis_counts[k]) || { min: 2, max: 150 };
    const getDelta = (M) => (Number.isFinite(Number(s.value.basis[M.energy])) ? Number((1 - Number(s.value.basis[M.energy])).toPrecision(4)) : null);
    const setDelta = (M, v) => { if (Number.isFinite(Number(v))) s.value.basis[M.energy] = Number((1 - Number(v)).toPrecision(8)); };
    return { s, d, modes, kernelOptions, lengthOptions, countOptions, countMode, setCount, setLengths, lab, rng, cnt, getDelta, setDelta };
  },
  template: `
  <div class="col gap-12" data-mblfplus-basis-settings>
    <p class="fp-note" v-if="s.basis.scale === 'data'" data-mblfplus-scale-data>This model chose its basis as FluoViz-mblfplus did before 1.4.0, treating the samples as draws of a process on the scale of the data, and keeps that choice so that it gives the same basis. <button type="button" class="btn sm quiet" data-mblfplus-scale-latent @click="s.basis.scale = 'latent'">Choose it on the scale of the log-shapes</button></p>
    <div v-for="M in modes" :key="M.name" class="col gap-8" :data-mblfplus-basis-mode="M.name">
      <b class="small">{{ M.title }}</b>
      <Field label="Kernel"><select v-model="s.basis[M.kernel]" :data-mblfplus-kernel="M.name"><option v-for="o in kernelOptions" :key="o.value" :value="o.value">{{ o.label }}</option></select></Field>
      <Field label="Length-scales"><Seg :model-value="s.basis[M.lengths] || 'auto'" @update:model-value="(v) => setLengths(M, v)" :options="lengthOptions" small :data-mblfplus-lengths="M.name"/></Field>
      <div class="mblfplus-fields" v-if="s.basis[M.lengths] === 'given'">
        <Field v-for="k in M.ls" :key="k" :label="lab(k)"><NumField v-model="s.basis[k]" :min="rng(k).min" :max="rng(k).max" small :data-mblfplus-basis="k"/></Field>
      </div>
      <Field label="Number of functions"><Seg :model-value="countMode(M)" @update:model-value="(v) => setCount(M, v)" :options="countOptions" small :data-mblfplus-count="M.name"/></Field>
      <div class="mblfplus-fields">
        <Field v-if="countMode(M) === 'given'" :label="cnt(M.count).label"><NumField v-model="s.basis[M.count]" :min="cnt(M.count).min" :max="cnt(M.count).max" small :data-mblfplus-basis="M.count"/></Field>
        <template v-else>
          <Field label="Share of the prior variance left out (delta)" help="The truncation rule keeps the fewest functions that leave out at most this share of the prior variance of the log-shapes of the classes (0.001 keeps 99.9 %): the expected squared error of cutting the basis, relative to the expected squared size of a class's log-shape. If the basis then cannot resolve the samples down to their measurement error, more functions are used, up to the largest number.">
            <NumField :model-value="getDelta(M)" @update:model-value="(v) => setDelta(M, v)" :min="0.00001" :max="0.1" :step="0.0001" small :data-mblfplus-delta="M.name"/></Field>
          <Field :label="lab(M.cap)"><NumField v-model="s.basis[M.cap]" :min="rng(M.cap).min" :max="rng(M.cap).max" small :data-mblfplus-basis="M.cap"/></Field>
        </template>
      </div>
    </div>
  </div>`,
};

export const PlusBasisChosen = {
  name: 'PlusBasisChosen',
  components: { PlusBasisViews },
  props: { ans: { type: Object, default: null } },
  setup(props) {
    const rows = computed(() => Object.keys(MODES).map((n) => ({ name: n, title: MODES[n].title, ch: modeChoice(props.ans, n),
      text: ((props.ans && props.ans.chosen) || []).find((c) => c.name === n)?.text || '' })).filter((r) => r.ch));
    const cands = (ch) => (ch.candidates || []).slice().sort((a, b) => b.loglik - a.loglik);
    const lsTxt = (ls) => (ls || []).map((x) => num(x, 3)).join(' × ');
    return { rows, cands, lsTxt, keepChosen, SHORT, SOURCE, NSOURCE, num, pct };
  },
  template: `
  <div class="col gap-12" data-mblfplus-basis-chosen>
    <p class="muted small" v-if="!rows.length">Choosing the kernels …</p>
    <div v-for="r in rows" :key="r.name" class="col gap-8" :data-mblfplus-chosen="r.name">
      <p class="fp-note">{{ r.text }}</p>
      <div class="table-wrap"><table class="table">
        <tbody>
          <tr><th>Kernel</th><td>{{ SHORT[r.ch.kernel] || r.ch.kernel }} <span class="muted">({{ SOURCE[r.ch.kernel_source] }})</span></td></tr>
          <tr><th>Length-scales (nm)</th><td>{{ lsTxt(r.ch.lengths) }} <span class="muted">({{ SOURCE[r.ch.lengths_source] }})</span></td></tr>
          <tr v-if="r.ch.scale"><th>Scale</th><td>{{ r.ch.scale === 'latent' ? 'the log-shapes of the classes' : 'the data (as before 1.4.0)' }}</td></tr>
          <tr v-if="r.ch.scale === 'latent' && r.ch.latent_amp"><th>Amplitude of the log-shapes</th><td>{{ num(r.ch.latent_amp, 3) }} <span class="muted">(the model's prior: median {{ num(r.ch.noise && r.ch.noise.amp || 2, 3) }})</span></td></tr>
          <tr><th>Functions</th><td>{{ r.ch.n_basis }} <span class="muted">({{ NSOURCE[r.ch.truncation.source] }}; the rule gives {{ r.ch.truncation.rule ?? 'more than computed' }})</span></td></tr>
          <tr><th>Prior variance left out</th><td>{{ pct(r.ch.truncation.left, 3) }} <span class="muted">(at most {{ pct(r.ch.truncation.delta, 3) }} asked)</span></td></tr>
        </tbody></table></div>
      <div class="table-wrap" v-if="(r.ch.candidates || []).length > 1"><table class="table" :data-mblfplus-candidates="r.name">
        <thead><tr><th>Candidate kernel</th><th>Length-scales (nm)</th><th>Log-likelihood against the best</th></tr></thead>
        <tbody><tr v-for="c in cands(r.ch)" :key="c.kernel" :class="{ ok: c.kernel === r.ch.kernel }"><td>{{ SHORT[c.kernel] || c.kernel }}</td><td>{{ lsTxt(c.lengths) }}</td><td>{{ c.delta === 0 ? 'the best' : num(c.delta, 3) }}</td></tr></tbody>
      </table></div>
      <p class="muted small" v-for="t in r.ch.notes || []" :key="t">{{ t }}</p>
      <PlusBasisViews :name="r.name" :ch="r.ch"/>
      <div v-if="r.ch.kernel_source === 'chosen' || r.ch.lengths_source === 'fitted'"><button type="button" class="btn sm quiet" :data-mblfplus-keep="r.name" @click="keepChosen(r.name, r.ch)">Keep these as given values</button></div>
    </div>
  </div>`,
};
