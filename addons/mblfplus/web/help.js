// The Help guide of the add-on "Non-negative latent classes": a list of pages on the left, the page on the right, previous / next at the bottom (the look of the guides of FluoViz).
// FluoViz loads this module from /addon-web/mblfplus/web/help.js (manifest: provides.help_tabs) and shows it as a tab of the Help page.  The page shown is in the address
// (#/help?tab=addon:mblfplus:mblfplus&topic=<id>).
import { computed, watch, nextTick } from 'vue';
import { Icon } from '/static/js/icons.js';
import { route, go } from '/static/js/router.js';
import { Callout } from '/static/js/components/Common.js';
import { helpParts } from '/addon-web/common/web/help.js';

const TAB = 'addon:mblfplus:mblfplus';
const { Ui, GLink, PLink } = helpParts(TAB);
const parts = { Ui, GLink, PLink, Callout };
const page = (id, icon, title, summary, template) => ({ id, icon, title, summary, component: { components: parts, template: `<div>${template}</div>` } });

const PAGES = [
  page('what', 'lightbulb-alt', 'What the models are', 'Non-negative classes with scores; MvtBLF+ and BFP',
`<p class="lead">Both models describe every EEM of your samples as a <b>sum of a few classes</b>. A class has a <b>shape</b>, the same in every sample, and a <b>score</b>, its strength in each sample. Shapes and scores are <b>non-negative</b>: a class can only add light, never take it away, as a fluorophore does. With the absorbance spectra switched on, every class also has a non-negative absorbance spectrum, driven by the same scores.</p>
<h2>MvtBLF+: classes of free shape</h2>
<p>Each class is a non-negative surface over the whole EEM, built from smooth basis functions (page 5). Nothing forces it to be one emission spectrum times one excitation spectrum, so a class can hold a group of fluorophores that always vary together, or a shape that shifts its peak along the excitation.</p>
<h2>BFP: a Bayesian PARAFAC</h2>
<p>Each class is an <b>emission spectrum times an excitation spectrum</b>, as in PARAFAC. With the absorbance, the two can be linked (<Ui>Linked to the absorbance</Ui>): the excitation spectrum of a class is then proportional to its absorbance spectrum (Kasha’s rule), and the class gets an <b>apparent quantum yield</b> — its fluorescence per unit of its absorbance, comparable between the classes of one model. <Ui>Dark classes</Ui> absorb but do not fluoresce: they are seen in the absorbance only. The <Ui>slack</Ui> allows each class a smooth departure from an exact product, and the page reports how large it is.</p>
<h2>Scores and covariates</h2>
<p>The scores are positive (log-normal). Numeric metadata chosen as <Ui>Covariates</Ui> shift the log-scores; the effect is reported as the <b>ratio</b> of a class’s scores between the 10th and the 90th percentile of the covariate (1 = no change), with its credible interval and the range the data cannot decide (page 4).</p>
<h2>Why Bayesian</h2>
<p>The posterior is sampled with Stan: every shape has a band, every score and ratio an interval, and the measurement error is learned together with the classes (page 3). All intervals on the page are 90 % credible intervals.</p>`),

  page('choose', 'layer-group', 'MvtBLF+ or BFP?', 'Which model for which question, and how many classes',
`<p class="lead">Both are fitted to the same data on their raw scale. They differ in what a class may look like.</p>
<table class="table"><thead><tr><th>Choose</th><th>When</th></tr></thead><tbody>
<tr><td><b>BFP</b></td><td>You expect each class to be one fluorophore or a group with one emission and one excitation spectrum, and you want those spectra (and, with the absorbance, the link to it and the apparent quantum yield). It has far fewer unknowns per class, so it is faster and its feasible set is usually narrower.</td></tr>
<tr><td><b>MvtBLF+</b></td><td>The classes need not be products of two spectra — a broad humic-like region whose emission shifts with the excitation, or overlapping fluorophores that never vary apart. It is slower and leaves more to the prior.</td></tr>
</tbody></table>
<p>A useful order: fit BFP first with <Ui>Quick look</Ui>; if its slack is large for a class, or the residuals of the samples (tab <Ui>Samples</Ui>) show structure, try MvtBLF+.</p>
<h2>How many classes</h2>
<p><Ui>Fluorescent classes</Ui> is a choice, not a cap: every class is used. Too few forces different patterns into one class (the misfit stays high and the residuals show structure); too many splits one pattern into two that trade off against each other — their bands widen and the feasible ranges of their covariate ratios grow. Compare a few numbers of classes and keep the smallest that leaves residuals like noise.</p>
<h2>Dark classes</h2>
<p>Use them only with the absorbance switched on and when the absorbance is clearly larger than the fluorescent classes explain (for example strongly absorbing, weakly fluorescent material). Their scores are in absorbance units.</p>`),

  page('noise', 'analysis', 'The measurement error', 'A floor, then proportional; learned from the data',
`<p class="lead">How large the noise of a measurement is decides how closely the classes must follow the data. The model does not take it as given: it learns it from the data, measurement by measurement (EEM and absorbance).</p>
<h2>Floor, then proportional</h2>
<p>With <Ui>Floor, then proportional</Ui> (the default) the standard deviation of the error at a signal μ is</p>
<p style="text-align:center"><i>sd(μ) = ( floor<sup>k</sup> + (c · |μ|)<sup>k</sup> )<sup>1/k</sup></i></p>
<p>Near zero signal it is the <b>floor</b> (the noise of the instrument with nothing to measure); well above the <b>knee</b>, floor / c, it is proportional to the signal with the <b>coefficient of variation</b> c; the <b>sharpness</b> k says how abruptly one gives way to the other. Its three numbers have priors from measured instrument noise; the tab <Ui>Measurement error</Ui> shows each posterior against its prior and the error as a function of the signal, with its band.</p>
<p>How to read it: a posterior on top of its prior says the data had little to add; one far from it says the data disagree with the instrument noise — usually because something the classes cannot describe (scatter left over, a class too few, a basis too smooth) is being read as noise. A coefficient of variation much larger than a few per cent deserves a look at the residuals.</p>
<h2>Constant</h2>
<p><Ui>Constant</Ui> uses one standard deviation at every signal level. It is simpler, but real noise grows with the signal: with one standard deviation the bright peaks, where the noise is largest, dominate the fit, and the error of the dark regions is overestimated, so their detail is smoothed away.</p>`),

  page('feasible', 'vector-square', 'The feasible set', 'What the data cannot decide, and how to read intervals next to it',
`<p class="lead">A non-negative factorisation is <b>not unique</b>. Several sets of class shapes and scores can describe the data equally well: one class can lend part of its shape to another as long as nothing becomes negative. The range of those solutions is the <b>feasible set</b>.</p>
<p>Inside the feasible set the data cannot choose; the <b>prior</b> does. A Bayesian fit always returns one posterior, so its intervals can be narrower than what the data alone support. The page therefore shows the feasible range next to every covariate ratio (tab <Ui>Covariates</Ui>, the grey bar and the column <Ui>Feasible range</Ui>). Where the credible interval is narrower than the feasible range, the column <Ui>What sets the interval</Ui> says <i>the prior</i>: report such an interval with that caveat, or not at all.</p>
<h2>What follows for the shapes</h2>
<p>The same holds for the shapes of the classes and their shares of the fluorescence: a narrow band does not show that the data alone fix the shape. The feasible set is small when every class has a region where it alone is present (a pixel or a wavelength no other class reaches); it is large when classes overlap everywhere.</p>
<h2>What follows for the names of classes</h2>
<p>A class that passes its checks is stable and reproducible; that does not say it is one substance. And a class’s share is its share of the fluorescence signal, not of the organic matter: classes differ in how efficiently they fluoresce.</p>`),

  page('grid', 'th', 'Grid and basis', 'Points are taken, never averaged; whether the basis resolves the data',
`<p class="lead">Before the fit the data are put on a grid and every class is built from smooth basis functions. The card <Ui>What will be fitted</Ui> shows both before you fit.</p>
<h2>The grid</h2>
<p>Under <Ui>Advanced: priors, grid, basis and sampler</Ui>, the spacings along the emission, the excitation and the absorbance (in nm) say how far apart the points are that the model sees. The points are <b>taken</b> from the data, never averaged: averaging neighbours would shrink the noise and break the measurement error model of page 3. A coarser grid makes the fit faster; a finer one is useful only while the classes have detail at that scale. The EEM may have at most 2 500 points.</p>
<h2>The basis</h2>
<p>Every class is a combination of smooth functions (a Gaussian-process basis) with the length-scales given along each axis: shorter length-scales follow narrower bands but need more functions. The basis keeps the share of the prior variance given, up to the largest number of functions allowed.</p>
<h2>Does the basis resolve the data?</h2>
<p>The check projects every sample on the basis and compares what is left with the noise the priors expect. A ratio near the expected value means the basis resolves the data (<Ui>resolves the data</Ui>). A larger ratio (<Ui>too smooth for the data</Ui>) means the narrowest band cannot be followed: part of the signal would then be read as proportional noise, and the coefficient of variation would be overestimated. Shorten the length-scales or allow more basis functions. Where there is too little signal for the comparison the check says so and passes no verdict.</p>`),

  page('sampler', 'clock-three', 'Fitting and its checks', 'Presets, how long a fit takes, convergence',
`<p class="lead">The posterior is sampled by Stan with several chains that start from different points. Their agreement is the check that the sampler found the posterior.</p>
<h2>The Stan engine</h2>
<p>The first fit needs <Ui>The Stan engine</Ui>: <Ui>Prepare the Stan engine</Ui> downloads it once into the add-on’s own folder (when the add-on Multimodal latent factors already has one, that one is used and nothing is downloaded). <Ui>Remove the Stan engine</Ui> frees the space; an engine shared with the other add-on is not removed from here.</p>
<h2>How long</h2>
<p><Ui>Quick look</Ui> takes minutes on a few dozen samples and is meant to try the settings; <Ui>Standard</Ui> is what the checks expect; <Ui>Thorough</Ui> is for a run that did not pass. A fit with many samples, classes or points can take hours. The bar under <Ui>Fit the model</Ui> shows the progress; you can leave the page meanwhile, and <Ui>Cancel</Ui> stops the sampler and saves nothing.</p>
<h2>The checks</h2>
<p>The tab <Ui>Checks</Ui> gives the verdict and the numbers behind it:</p>
<ul>
<li><b>R-hat</b> compares the chains: at most 1.01 means they agree.</li>
<li><b>Effective sample size</b> (bulk and tail): how many independent draws the chains are worth; below 100 intervals are rough, 400 is wanted for final results.</li>
<li><b>Divergent transitions</b>: the sampler met a region it could not explore. Raise the <Ui>Target acceptance rate</Ui> (0.95, 0.99).</li>
<li><b>Largest tree depth</b>: many iterations there mean the sampler is slow, often because classes trade off along the feasible set.</li>
<li><b>E-BFMI</b> below 0.3: the scale of the posterior is explored poorly.</li>
</ul>
<Callout kind="warning">Do not interpret the classes of a fit that did not pass its checks: fit again, longer or with other settings.</Callout>`),

  page('results', 'chart-line', 'Reading the results', 'The six tabs and the variables the model publishes',
`<p class="lead">A fitted model is stored with the project as <i>mblfplus-1</i>, <i>mblfplus-2</i> …; the bar at the top opens an earlier one, and <Ui>Fit again with the same settings</Ui> refits it on the current data.</p>
<ul>
<li><b><Ui>Classes</Ui></b>: every class as its mean contribution to the samples (shape times mean score, in the units of the data), with the 5 % and 95 % pictures; its share of the fluorescence; for BFP its emission and excitation spectra, apparent quantum yield and slack; its absorbance spectrum.</li>
<li><b><Ui>Scores</Ui></b>: the score of every class in every sample with its interval, and <Ui>Download the scores (CSV)</Ui>.</li>
<li><b><Ui>Covariates</Ui></b> (when there are any): the ratio of the scores between the 10th and the 90th percentile of each covariate, the feasible range beside it, the probability of an increase, and the change per unit.</li>
<li><b><Ui>Measurement error</Ui></b>: page 3.</li>
<li><b><Ui>Samples</Ui></b>: a table of the samples with their misfit and scores (sortable; click a row), and for the chosen sample its data, the fitted EEM, the residual and each class’s part.</li>
<li><b><Ui>Checks</Ui></b>: page 6, the basis check of page 5 and the notes.</li>
</ul>
<p>The box <Ui>What this cannot tell you</Ui> under the tabs lists what the result does not say.</p>
<h2>Variables</h2>
<p>The scores are published as variables of the samples, so they appear in the Plots page and in every selector: <i>mblfplus_c1</i>, <i>mblfplus_c2</i> … for the fluorescent classes, <i>mblfplus_d1</i> … for the dark classes, each with its posterior standard deviation as <i>mblfplus_c1_sd</i> …, and <i>mblfplus_misfit</i>, the misfit of the EEM of every sample (with the absorbance also <i>mblfplus_misfit_abs</i>). The misfit is in-sample: optimistic for new samples.</p>`),
];
const IDS = PAGES.map((p) => p.id);

export default {
  name: 'MblfplusGuide',
  components: { Icon },
  setup() {
    const topic = computed(() => (IDS.includes(route.query.topic) ? route.query.topic : IDS[0]));
    const idx = computed(() => IDS.indexOf(topic.value));
    const pg = computed(() => PAGES[idx.value]);
    const prev = computed(() => PAGES[idx.value - 1] || null);
    const next = computed(() => PAGES[idx.value + 1] || null);
    const open = (id) => go('/help', { tab: TAB, topic: id });
    watch(topic, () => nextTick(() => window.scrollTo({ top: 0 })));
    return { PAGES, topic, idx, pg, prev, next, open };
  },
  template: `
  <div class="guide" data-mblfplus-guide>
    <nav class="guide-nav" aria-label="Pages of the guide to the non-negative latent classes">
      <div class="eyebrow">Non-negative latent classes (add-on)</div>
      <button v-for="(p, i) in PAGES" :key="p.id" class="guide-link" :class="{ on: p.id === topic }" :data-topic="p.id" :aria-current="p.id === topic ? 'page' : null" @click="open(p.id)">
        <span class="n">{{ i + 1 }}</span><span class="grow"><b>{{ p.title }}</b><small>{{ p.summary }}</small></span></button>
    </nav>
    <article class="guide-body">
      <div class="guide-head"><Icon :name="pg.icon" size="22"/><div><div class="eyebrow">Page {{ idx + 1 }} of {{ PAGES.length }}</div><h2 class="h2" data-mblfplus-guide-title>{{ pg.title }}</h2></div></div>
      <component :is="pg.component" :key="pg.id"/>
      <div class="guide-pager" style="flex-wrap:wrap;gap:8px">
        <button class="btn" v-if="prev" style="white-space:normal;max-width:100%;height:auto;text-align:left" @click="open(prev.id)"><Icon name="angle-left" size="15"/>{{ prev.title }}</button><span class="grow"></span>
        <button class="btn primary" v-if="next" style="white-space:normal;max-width:100%;height:auto;text-align:left" @click="open(next.id)">{{ next.title }}<Icon name="angle-right" size="15"/></button>
      </div>
    </article>
  </div>`,
};
