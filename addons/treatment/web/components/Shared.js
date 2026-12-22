// What the two pages share: the state (module level, so a page is found as it was left), the values of a variable, the choice of the read-outs, the list of what the numbers cannot say.
import { reactive, ref, computed, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { get, download, rows2d } from '/static/js/api.js';
import { store } from '/static/js/store.js';
import { fmt } from '/static/js/util.js';
import { Field, HelpTip } from '/static/js/components/Common.js';
import { VarSelect } from '/static/js/components/VarSelect.js';
import { labelOf } from '/static/js/variables.js';
import { makeParts } from '/addon-web/common/web/parts.js';

export const BASE = '/api/addon/treatment';
export const { Verdict, Section } = makeParts({ name: 'Treatment', prefix: 'tr' });

export const S = reactive({
  choices: null, choicesError: '',
  removals: { rid: null, data: null, error: '', step: null, before: null, after: null, pair: null, model: null, readouts: ['peak:T', 'peak:C'], interval: 't', stands: {}, levels: [], check: null, checkError: '' },
  doses: { rid: null, data: null, error: '', dose: null, unit: 'mg/L', refKey: null, refLevel: null, series: null, dilutions: false, model: null, readouts: ['peak:T', 'peak:C'], removal: 50, at: null,
    error_model: 'relative', floor: 'free', isotherm: false, levels: [], check: null, checkError: '', shown: 0, iso: 0, log: false },
});

export async function loadChoices() {
  if (!store.project || !store.project.has_data) return;
  try { S.choices = await get(`${BASE}/choices`, null, { quiet: true }); S.choicesError = ''; } catch (e) { S.choicesError = e.message; return; }
  for (const page of [S.removals, S.doses]) {                          // a model that was deleted leaves the page, with its components
    if (page.model && !S.choices.models.some((m) => m.id === page.model)) page.model = null;
    if (!page.model && !page.touched && S.choices.models.length) page.model = S.choices.models[S.choices.models.length - 1].id;
  }
}

export async function loadLevels(key) {
  if (!key) return [];
  try { return (await get(`${BASE}/levels`, { key }, { quiet: true })).levels; } catch { return []; }
}

/** A matrix of the server as rows (small ones come as lists, large ones as typed arrays). */
export const rowsOf = (a) => (!a ? [] : Array.isArray(a) ? a : rows2d(a));
const num = (x) => (x === null || x === undefined || Number.isNaN(x) ? null : x);
/** 0.123 -> '12 %' */
export const pc = (x, d = 0) => (num(x) === null ? '–' : `${(100 * x).toFixed(d)} %`.replace('-', '−'));
export const range = (lo, hi, f = pc) => (num(lo) === null && num(hi) === null ? '–' : `${f(lo)} to ${f(hi)}`);
export const n3 = (x) => (num(x) === null ? '–' : fmt(x, 3));
export const pText = (p) => (num(p) === null ? '–' : p < 0.001 ? '< 0.001' : p.toFixed(3));

/** The choice of the read-outs: the PARAFAC model, peaks, regions, components, absorbance, points, boxes and variables. */
export const ReadoutPicker = {
  name: 'ReadoutPicker',
  components: { Icon, Field, HelpTip, VarSelect },
  props: { page: { type: Object, required: true } },
  setup(props) {
    const P = props.page, wl = ref(''), place = ref(''), problem = ref('');
    const C = computed(() => S.choices);
    const model = computed(() => (C.value ? C.value.models.find((m) => m.id === P.model) : null));
    const peaks = computed(() => (C.value ? C.value.readouts.filter((r) => r.group === 'peak') : []));
    const regions = computed(() => (C.value ? C.value.readouts.filter((r) => r.group === 'region') : []));
    const comps = computed(() => (model.value ? Array.from({ length: model.value.components }, (_, k) => ({ key: `component:${k + 1}`, label: `C${k + 1}`, available: true, where: 'Fmax of the component', words: '' })) : []));
    const has = (k) => P.readouts.includes(k);
    const toggle = (k) => { P.readouts = has(k) ? P.readouts.filter((x) => x !== k) : [...P.readouts, k]; };
    const add = (k) => { if (!has(k)) P.readouts = [...P.readouts, k]; };
    const extra = computed(() => P.readouts.filter((k) => /^(abs|point|box|var):/.test(k)));
    const word = (k) => (k.startsWith('abs:') ? `A${k.slice(4)}` : k.startsWith('var:') ? labelOf(k.slice(4)) : k.startsWith('point:') ? `Ex / Em ${k.slice(6).replace(':', ' / ')}` : `Box ${k.slice(4).replace(':', ' / ')}`);
    function addWl() {
      const v = Number(String(wl.value).replace(',', '.')), r = C.value && C.value.absorbance;
      if (!r || !(v >= r[0] && v <= r[1])) { problem.value = r ? `Type a wavelength between ${r[0]} and ${r[1]} nm.` : 'This project has no absorbance spectra.'; return; }
      problem.value = ''; add(`abs:${v}`); wl.value = '';
    }
    function addPlace() {
      const t = String(place.value).replace(/[–—]/g, '-').replace(/\s+/g, ''), one = /^(\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)$/.exec(t), box = /^(\d+(?:\.\d+)?-\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?-\d+(?:\.\d+)?)$/.exec(t);
      if (!one && !box) { problem.value = 'Write a point as 275/340, or a box as 250-280/380-480 (excitation first, in nm).'; return; }
      problem.value = ''; add(one ? `point:${one[1]}:${one[2]}` : `box:${box[1]}:${box[2]}`); place.value = '';
    }
    watch(() => P.model, () => { P.readouts = P.readouts.filter((k) => !k.startsWith('component:') || (model.value && Number(k.slice(10)) <= model.value.components)); });
    const setModel = (e) => { P.touched = true; P.model = e.target.value || null; };
    return { P, C, model, peaks, regions, comps, has, toggle, extra, word, wl, place, addWl, addPlace, add, problem, setModel };
  },
  template: `
  <div class="col gap-12 tr-picker" v-if="C" data-tr-picker>
    <Field label="PARAFAC model" style="max-width:420px" help="Its components are read-outs too (their Fmax), and it says what each peak or region is made of.">
      <select class="select sm" :value="P.model || ''" @change="setModel" data-tr-model><option value="">No model</option><option v-for="m in C.models" :key="m.id" :value="m.id">{{ m.title }} ({{ m.components }} components{{ m.how === 'applied' ? ', applied' : '' }}{{ m.stale ? ', outdated' : '' }})</option></select></Field>
    <p class="muted xs" v-if="C.saved.length" style="margin:0">Saved models that are not applied to these samples yet: {{ C.saved.join(', ') }}. Apply one on the page Saved models to use it here.</p>
    <div class="tr-group"><span class="tr-lab">Peaks</span><button v-for="r in peaks" :key="r.key" type="button" class="chip" :class="{ on: has(r.key) }" :disabled="!r.available && !has(r.key)" :aria-pressed="has(r.key)" :data-tr-readout="r.key" v-tip="r.where + ' · ' + r.words + (r.available ? '' : ' (outside these EEMs)')" @click="toggle(r.key)">{{ r.label.replace('Peak ', '') }}</button></div>
    <div class="tr-group"><span class="tr-lab">Regions</span><button v-for="r in regions" :key="r.key" type="button" class="chip" :class="{ on: has(r.key) }" :disabled="!r.available && !has(r.key)" :aria-pressed="has(r.key)" :data-tr-readout="r.key" v-tip="r.where + ' · ' + r.words + (r.available ? '' : ' (outside these EEMs)')" @click="toggle(r.key)">{{ r.label.replace('Region ', '') }}</button></div>
    <div class="tr-group" v-if="comps.length"><span class="tr-lab">Components</span><button v-for="r in comps" :key="r.key" type="button" class="chip" :class="{ on: has(r.key) }" :aria-pressed="has(r.key)" :data-tr-readout="r.key" @click="toggle(r.key)">{{ r.label }}</button></div>
    <div class="row wrap" style="gap:12px 18px;align-items:flex-end">
      <Field v-if="C.absorbance" label="Absorbance at (nm)"><div class="row"><input class="input sm" style="width:84px" inputmode="decimal" placeholder="254" v-model="wl" @keydown.enter.prevent="addWl" data-tr-wl/><button type="button" class="btn sm" @click="addWl" data-tr-wl-add>Add</button></div></Field>
      <Field label="Point or box (nm)" help="A point as 275/340 (excitation / emission), a box as 250-280/380-480. A box gives its volume."><div class="row"><input class="input sm" style="width:150px" placeholder="275/340" v-model="place" @keydown.enter.prevent="addPlace" data-tr-place/><button type="button" class="btn sm" @click="addPlace">Add</button></div></Field>
      <Field label="Another variable" style="width:250px" help="Any number the project has for its samples, for example the dissolved organic carbon."><VarSelect :model-value="null" small :kinds="['numeric']" placeholder="Add a variable …" @update:model-value="(k) => k && add('var:' + k)" data-tr-var/></Field>
    </div>
    <p class="small" style="margin:0;color:var(--st-critical-ink)" v-if="problem" role="alert">{{ problem }}</p>
    <div class="tr-group" v-if="extra.length"><span class="tr-lab">Added</span><button v-for="k in extra" :key="k" type="button" class="chip on" :data-tr-readout="k" v-tip="'Remove'" @click="toggle(k)">{{ word(k) }} ×</button></div>
  </div>`,
};

/** What the numbers cannot say: the caveats of a result, the important ones first. */
export const Limits = {
  name: 'Limits',
  components: { Icon },
  props: { items: { type: Array, required: true } },
  setup(props) {
    const list = computed(() => [...props.items].sort((a, b) => (a.level === 'warning' ? 0 : 1) - (b.level === 'warning' ? 0 : 1)));
    return { list };
  },
  template: `
  <div class="card" data-tr-limits><div class="card-head"><h3>What these numbers cannot say</h3></div><div class="card-body"><ul class="tr-limits">
    <li v-for="(c, i) in list" :key="i" :data-caveat="c.id" :class="c.level"><Icon :name="c.level === 'warning' ? 'exclamation-triangle' : 'info-circle'" size="15"/><span><b v-if="c.subject">{{ c.subject }}: </b>{{ c.text }}</span></li></ul></div></div>`,
};

export const Downloads = {
  name: 'Downloads',
  components: { Icon },
  props: { page: String, rid: String, items: Array },                     // items: [{what, label}]
  setup(props) { return { save: (w) => download(`${BASE}/${props.page}/${props.rid}/export?what=${w}`, `${props.rid}-${w}.csv`) }; },
  template: `<div class="row wrap"><button v-for="x in items" :key="x.what" type="button" class="btn sm" :data-tr-download="x.what" @click="save(x.what)"><Icon name="download-alt" size="15"/>{{ x.label }}</button></div>`,
};
