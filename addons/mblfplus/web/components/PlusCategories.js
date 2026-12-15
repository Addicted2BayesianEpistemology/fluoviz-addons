// Category covariates (review item 23), two self-contained components:
//
// * PlusCategoryPicker (:settings, :defaults): the metadata columns with levels (GET /defaults `categories`: [{key, label, n, levels: [{level, n}], usable, why}]); a chosen
//   one is added to `settings.covariates` and coded by `settings.categories[key] = {coding: 'reference' | 'sum', reference}` (request field `input.categories`).
// * PlusCategoryEffects (:cov, an entry of the payload's `covariates` with kind 'category'; :caveats): every level against the reference (or the average of the levels), per
//   class the ratio of the scores with its interval, P(increase) and the feasible range; and any two levels (GET /{rid}/contrast?key=&a=&b=).
import { computed, reactive } from 'vue';
import { Seg } from '/static/js/components/Common.js';
import { loadContrast } from './PlusActions.js';
import { pct, nTxt } from './PlusCommon.js';

const ratioTxt = (x) => (x === null || x === undefined || !Number.isFinite(x) ? '–' : x >= 100 || x < 0.01 ? x.toExponential(1) : x.toFixed(x >= 10 ? 1 : 2));
const band = (b, med) => (b ? `${ratioTxt(b.median)} (${ratioTxt(b.q05)} to ${ratioTxt(b.q95)})` : ratioTxt(med));
const SETS = { prior: 'the prior', data: 'the data', both: 'both', unknown: '–' };
const CODINGS = [{ value: 'reference', label: 'Against a reference level' }, { value: 'sum', label: 'Against the average of the levels' }];

export const PlusCategoryPicker = {
  name: 'PlusCategoryPicker',
  components: { Seg },
  props: { settings: { type: Object, required: true }, defaults: { type: Object, default: null } },
  setup(props) {
    const cats = computed(() => (props.defaults && props.defaults.categories) || []);
    const on = (k) => props.settings.covariates.includes(k);
    const toggle = (c) => {
      const a = props.settings.covariates, i = a.indexOf(c.key);
      if (!props.settings.categories) props.settings.categories = {};
      if (i >= 0) { a.splice(i, 1); delete props.settings.categories[c.key]; }
      else { a.push(c.key); props.settings.categories[c.key] = { coding: 'reference', reference: c.levels[0].level }; }
    };
    const coding = (k) => props.settings.categories[k] || (props.settings.categories[k] = { coding: 'reference', reference: null });
    return { cats, on, toggle, coding, CODINGS, nTxt, max: computed(() => (props.defaults && props.defaults.max_levels) || 8) };
  },
  template: `
  <div class="col gap-8" data-mblfplus-categories>
    <p class="fp-note" v-if="!cats.length">The project has no metadata with levels (text or categories).</p>
    <div v-for="c in cats" :key="c.key" class="col gap-4" :data-mblfplus-category="c.key">
      <label class="check"><input type="checkbox" :checked="on(c.key)" :disabled="!c.usable" @change="toggle(c)"/> {{ c.label }}
        <span class="muted xs">({{ c.levels.map((l) => l.level + ': ' + l.n).join(', ') }})</span><span class="muted xs" v-if="!c.usable"> not usable: {{ c.why }}</span></label>
      <div class="row gap-8" v-if="on(c.key)" style="padding-left:22px">
        <Seg v-model="coding(c.key).coding" :options="CODINGS" small :data-mblfplus-coding="c.key"/>
        <label class="small" v-if="coding(c.key).coding === 'reference'">Reference level
          <select v-model="coding(c.key).reference" :data-mblfplus-reference="c.key"><option v-for="l in c.levels" :key="l.level" :value="l.level">{{ l.level }}</option></select></label>
      </div>
    </div>
    <p class="fp-note">A category adds one coefficient per level but one; each level is reported as the ratio of the scores to the reference level, or to the average of the levels. At most {{ max }} levels, and at least 2 samples in every level.</p>
  </div>`,
};

export const PlusCategoryEffects = {
  name: 'PlusCategoryEffects',
  props: { cov: { type: Object, required: true } },
  setup(props) {
    const levels = computed(() => props.cov.levels.map((l) => l.level));
    const f = reactive({ a: levels.value[0], b: levels.value[1] ?? '', busy: false, error: '', out: null });
    const compare = async () => {
      f.busy = true; f.error = '';
      try { f.out = await loadContrast(props.cov.key, f.a, f.b === '' ? null : f.b); } catch (e) { f.error = e.message || 'The two levels could not be compared.'; f.out = null; }
      f.busy = false;
    };
    return { levels, f, compare, ratioTxt, band, pct, SETS };
  },
  template: `
  <div class="col gap-8" :data-mblfplus-category-effects="cov.key">
    <p class="small muted">Levels: {{ cov.levels.map((l) => l.level + ' (' + l.n + ' samples)').join(', ') }}. Every level against {{ cov.against }}, the other covariates at their mean.</p>
    <div class="table-wrap"><table class="table" data-mblfplus-category-table>
      <thead><tr><th>Level</th><th>Class</th><th>Ratio (90 % interval)</th><th>Feasible range</th><th>P(increase)</th><th>What sets the interval</th></tr></thead>
      <tbody><template v-for="c in cov.contrasts" :key="c.level"><tr v-for="r in c.classes" :key="c.level + r.k">
        <td>{{ c.level }}</td><td>{{ r.name }}</td><td>{{ ratioTxt(r.ratio.median) }} ({{ ratioTxt(r.ratio.q05) }} to {{ ratioTxt(r.ratio.q95) }})</td>
        <td class="wrap">{{ band(r.feasible_low_band, r.feasible_low) }} to {{ band(r.feasible_high_band, r.feasible_high) }}</td><td>{{ pct(r.prob_up, 0) }}</td><td>{{ SETS[r.sets || 'unknown'] }}</td>
      </tr></template></tbody>
    </table></div>
    <div class="row gap-8" data-mblfplus-contrast-form>
      <label class="small">Compare <select v-model="f.a" data-mblfplus-contrast-a><option v-for="l in levels" :key="l" :value="l">{{ l }}</option></select></label>
      <label class="small">with <select v-model="f.b" data-mblfplus-contrast-b><option v-for="l in levels" :key="l" :value="l">{{ l }}</option><option value="">the average of the levels</option></select></label>
      <button type="button" class="btn sm" :disabled="f.busy || f.a === f.b" @click="compare" data-mblfplus-contrast-go>Compare</button>
    </div>
    <p class="small warn" v-if="f.error">{{ f.error }}</p>
    <div class="table-wrap" v-if="f.out"><table class="table" data-mblfplus-contrast-table>
      <thead><tr><th>Class</th><th>Ratio {{ f.out.a }} / {{ f.out.against }} (90 % interval)</th><th>Feasible range</th><th>P(increase)</th></tr></thead>
      <tbody><tr v-for="r in f.out.classes" :key="r.k"><td>{{ r.name }}</td><td>{{ ratioTxt(r.ratio.median) }} ({{ ratioTxt(r.ratio.q05) }} to {{ ratioTxt(r.ratio.q95) }})</td>
        <td class="wrap">{{ band(r.feasible_low_band, r.feasible_low) }} to {{ band(r.feasible_high_band, r.feasible_high) }}</td><td>{{ pct(r.prob_up, 0) }}</td></tr></tbody>
    </table></div>
  </div>`,
};
