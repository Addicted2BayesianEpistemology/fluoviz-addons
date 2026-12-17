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
<p>Each class is a non-negative surface over the whole EEM, built from smooth basis functions (page 6). Nothing forces it to be one emission spectrum times one excitation spectrum, so a class can hold a group of fluorophores that always vary together, or a shape that shifts its peak along the excitation.</p>
<h2>BFP: a Bayesian PARAFAC</h2>
<p>Each class is an <b>emission spectrum times an excitation spectrum</b>, as in PARAFAC. With the absorbance, the two can be linked (<Ui>Linked to the absorbance</Ui>): the excitation spectrum of a class is then proportional to its absorbance spectrum (Kasha’s rule), and the class gets an <b>apparent quantum yield</b>: its fluorescence per unit of its absorbance, comparable between the classes of one model. <Ui>Dark classes</Ui> absorb but do not fluoresce: they are seen in the absorbance only. The slack (<Ui>Allow a smooth departure from a product (slack)</Ui>) allows each class a smooth departure from an exact product, and the page reports how large it is and what it suggests (page 9). With the link, <Ui>Allow a deviation from Kasha’s rule (h)</Ui> lets the absorbance of each class depart smoothly from its excitation spectrum (page 9).</p>
<h2>Scores and covariates</h2>
<p>The scores are positive (log-normal). Numeric metadata chosen as <Ui>Covariates</Ui> shift the log-scores; the effect is reported as the <b>ratio</b> of a class’s scores between the 10th and the 90th percentile of the covariate (1 = no change), with its credible interval and the range the data cannot decide (page 5).</p>
<h2>Categories</h2>
<p>Metadata with levels, such as a site or a treatment, can be chosen as covariates too (at most 8 levels, at least 2 samples in each). Choose how a category is coded: <Ui>Against a reference level</Ui> (you pick the level) or <Ui>Against the average of the levels</Ui>. The tab <Ui>Covariates</Ui> then gives, for every level, the ratio of each class’s scores to the reference (or to the average), with its interval, the probability of an increase and the feasible range. <Ui>Compare</Ui> below the table compares any two levels. A saved model reads the level of a new sample from its metadata; a level the model was not fitted with is treated as an unknown covariate, and the reasons say which level it was.</p>
<h2>Why Bayesian</h2>
<p>The posterior is sampled with Stan: every shape has a band, every score and ratio an interval, and the measurement error is learned together with the classes (page 4). All intervals on the page are 90 % credible intervals.</p>`),

  page('steps', 'list-ol', 'The nine steps of the page', 'What each step does, in the order of the page',
`<p class="lead">The page is a row of nine steps, like the Functional PCA page. The first five choose and fit a model, the last four read and use it. A step with a warning sign needs your attention; <Ui>Back</Ui> and <Ui>Next</Ui> at the bottom of each step move through them, and the choices are kept with the project.</p>
<ol>
<li><b><Ui>1 · What to model</Ui></b>: the EEMs always, <Ui>Use the absorbance spectra</Ui> when the project has them (and <Ui>Use samples that lack the absorbance</Ui>), the numeric covariates and the categories. <Ui>The samples of the model</Ui> says how many samples are used and lists the ones left out with the reason. <Ui>Use the recommended settings</Ui> fills steps 1 to 4 with a first model and opens step 5.</li>
<li><b><Ui>2 · Domain</Ui></b>: the part of the EEM and of the absorbance the model sees and the points it takes (page 6). <Ui>Points of the model</Ui> chooses all the data or a share of them, and the page shows the points over the mean EEM, how long a fit may take, and the limit of the basis.</li>
<li><b><Ui>3 · Basis</Ui></b>: the basis of the classes: <Ui>Kernel, length-scales and size</Ui> (chosen from the data unless you give them), <Ui>What the data chose</Ui>, <Ui>Does the basis resolve the data?</Ui> and <Ui>The first basis functions</Ui> (page 6).</li>
<li><b><Ui>4 · Model and sampler</Ui></b>: MvtBLF+ or BFP (page 3, and page 9 for the slack and h), the number of classes, the <Ui>Measurement error</Ui> (page 4), <Ui>Other priors</Ui>, <Ui>Length of the sampling</Ui> with <Ui>Advanced</Ui>, and the leave-one-out switch. At the end, <Ui>How many classes, and which model</Ui> compares several fits (page 11).</li>
<li><b><Ui>5 · Fit</Ui></b>: <Ui>The Stan engine</Ui>, <Ui>What will be fitted</Ui> (every choice with a button back to its step, the samples, the points, the basis check), <Ui>Random seed</Ui>, <Ui>Title of the result</Ui> and <Ui>Fit the model</Ui> (page 7). When the fit ends, step 6 opens.</li>
<li><b><Ui>6 · Results</Ui></b>: the tabs <Ui>Classes</Ui>, <Ui>Scores</Ui>, <Ui>Covariates</Ui>, <Ui>Measurement error</Ui> and <Ui>Samples</Ui> (page 8).</li>
<li><b><Ui>7 · Prediction</Ui></b>: one measurement of a sample from the other, and the samples not in the fit (page 15).</li>
<li><b><Ui>8 · Checks</Ui></b>: the tabs <Ui>Convergence</Ui>, <Ui>Leave-one-out</Ui>, <Ui>Basis</Ui>, <Ui>Stability</Ui> and <Ui>Versions</Ui> (pages 7 and 11).</li>
<li><b><Ui>9 · Use</Ui></b>: the variables, clustering and plots, <Ui>Save this model</Ui>, the downloads and the methods paragraph (pages 12 and 13).</li>
</ol>
<p>Steps 6 to 9 show the model open in the bar at the top. Without one they say so and lead to step 5. When the data changed after the fit, a note says so on each of them.</p>`),

  page('choose', 'layer-group', 'MvtBLF+ or BFP?', 'Which model for which question, and how many classes',
`<p class="lead">Both are fitted to the same data on their raw scale. They differ in what a class may look like.</p>
<table class="table"><thead><tr><th>Choose</th><th>When</th></tr></thead><tbody>
<tr><td><b>BFP</b></td><td>You expect each class to be one fluorophore or a group with one emission and one excitation spectrum, and you want those spectra (and, with the absorbance, the link to it and the apparent quantum yield). It has far fewer unknowns per class, so it is faster and its feasible set is usually narrower.</td></tr>
<tr><td><b>MvtBLF+</b></td><td>The classes need not be products of two spectra: a broad humic-like region whose emission shifts with the excitation, or overlapping fluorophores that never vary apart. It is slower and leaves more to the prior.</td></tr>
</tbody></table>
<p>A useful order: fit BFP first with <Ui>Quick look</Ui> and the slack on; if the slack says <i>a group of fluorophores</i> for a class (page 9), or the residuals of the samples (tab <Ui>Samples</Ui>) show structure, try MvtBLF+ (the button <Ui>Fit MvtBLF+ with these settings</Ui> beside the verdict). Not sure where to start? <Ui>Use the recommended settings</Ui> at the top of step 1 puts MvtBLF+ with two classes, the absorbance (when the project has it), no covariates and <Ui>Quick look</Ui> in steps 1 to 4, and opens step 5.</p>
<h2>How many classes</h2>
<p><Ui>Fluorescent classes</Ui> is an upper limit. The prior on the size of each class (the typical level of its scores) shrinks a class the data do not need towards zero, and the tab <Ui>Classes</Ui> of step 6 then says so: <i>The data use 2 of the 3 fluorescent classes</i> (page 10). Too few classes force different patterns into one (the misfit stays high and the residuals show structure); too many split one pattern into two that trade off against each other: their bands widen, their scores are strongly correlated (tab <Ui>Scores</Ui>) and the feasible ranges of their covariate ratios grow. The card <Ui>How many classes, and which model</Ui> in step 4 does the comparison for you: it fits several numbers of classes, one model or both, and compares them on the data (page 11).</p>
<h2>Dark classes</h2>
<p>Use them only with the absorbance switched on and when the absorbance is clearly larger than the fluorescent classes explain (for example strongly absorbing, weakly fluorescent material). Their scores are in absorbance units.</p>`),

  page('noise', 'analysis', 'The measurement error', 'A floor, then proportional; learned from the data',
`<p class="lead">How large the noise of a measurement is decides how closely the classes must follow the data. The model does not take it as given: it learns it from the data, measurement by measurement (EEM and absorbance).</p>
<h2>Floor, then proportional</h2>
<p>With <Ui>Floor, then proportional</Ui> (the default) the standard deviation of the error at a signal μ is</p>
<p style="text-align:center"><i>sd(μ) = ( floor<sup>k</sup> + (c · |μ|)<sup>k</sup> )<sup>1/k</sup></i></p>
<p>Near zero signal it is the <b>floor</b> (the noise of the instrument with nothing to measure); well above the <b>knee</b>, floor / c, it is proportional to the signal with the <b>coefficient of variation</b> c; the <b>sharpness</b> k says how abruptly one gives way to the other. Its three numbers have priors from measured instrument noise; the tab <Ui>Measurement error</Ui> shows each posterior against its prior and the error as a function of the signal, with its band.</p>
<p>The priors can be changed in step 4, under <Ui>Priors of the measurement error</Ui>: for each of the fluorescence and the absorbance, the median of the prior of the floor (for the fluorescence as a share of the median signal, for the absorbance in absorbance units), of c and of k, and how wide each prior is (the SD of its logarithm). Change them when you know your instrument: for example a noisier detector (a larger floor) or a lamp that drifts (a larger c). <Ui>Back to the defaults</Ui> restores them and the other priors.</p>
<p>How to read it: a posterior on top of its prior says the data had little to add; one far from it says the data disagree with the instrument noise, usually because something the classes cannot describe (scatter left over, a class too few, a basis too smooth) is being read as noise. A coefficient of variation much larger than a few per cent deserves a look at the residuals.</p>
<h2>Constant</h2>
<p><Ui>Constant</Ui> uses one standard deviation at every signal level. It is simpler, but real noise grows with the signal: with one standard deviation the bright peaks, where the noise is largest, dominate the fit, and the error of the dark regions is overestimated, so their detail is smoothed away.</p>`),

  page('feasible', 'vector-square', 'The feasible set', 'What the data cannot decide, and how to read intervals next to it',
`<p class="lead">A non-negative factorisation is <b>not unique</b>. Several sets of class shapes and scores can describe the data equally well: one class can lend part of its shape to another as long as nothing becomes negative. The range of those solutions is the <b>feasible set</b>.</p>
<p>Inside the feasible set the data cannot choose; the <b>prior</b> does. A Bayesian fit always returns one posterior, so its intervals can be narrower than what the data alone support. The page therefore shows the feasible range next to every covariate ratio (tab <Ui>Covariates</Ui>, the grey bar and the column <Ui>Feasible range</Ui>). </p>
<h2>What sets the interval</h2>
<p>The feasible range is computed for every posterior draw, so its two bounds have intervals too; the table shows each bound as its median with its 90 % interval, and the chart draws the range between the medians (darker) and between the 5 % end of the lower bound and the 95 % end of the upper (paler). The column <Ui>What sets the interval</Ui> compares the credible interval of the ratio with these, interval with interval:</p>
<ul>
<li><b>the data</b>: the credible interval reaches beyond the whole feasible range on both sides (below the 5 % end of the lower bound and above the 95 % end of the upper). The uncertainty of the data is larger than what they cannot decide.</li>
<li><b>the prior</b>: the feasible range reaches clearly beyond the credible interval on at least one side (the 95 % end of the lower bound below the interval, or the 5 % end of the upper bound above it), and the interval does not reach beyond the range on either side. Inside the range the prior picked the answer: report such an interval with that caveat, or not at all.</li>
<li><b>both</b>: anything in between, for example an interval that reaches below the range but stays inside it above, or ends that are not clearly apart.</li>
</ul>
<h2>What follows for the shapes</h2>
<p>The same holds for the shapes of the classes and their shares of the fluorescence: a narrow band does not show that the data alone fix the shape. The feasible set is small when every class has a region where it alone is present (a pixel or a wavelength no other class reaches); it is large when classes overlap everywhere.</p>
<h2>What follows for the names of classes</h2>
<p>A class that passes its checks is stable and reproducible; that does not say it is one substance. And a class’s share is its share of the fluorescence signal, not of the organic matter: classes differ in how efficiently they fluoresce.</p>`),

  page('grid', 'th', 'Points and basis', 'All the data or a share placed where the samples bend; whether the basis resolves the data',
`<p class="lead">Before the fit the model's points are chosen (step 2) and every class is built from smooth basis functions (step 3). The card <Ui>What will be fitted</Ui> of step 5 sums both up before you fit.</p>
<h2>The points of the model</h2>
<p>In step 2, <Ui>Limit the emission range</Ui> and <Ui>Limit the excitation range</Ui> keep a part of the EEM, and <Ui>Minimum coverage of a pixel</Ui> leaves out the pixels measured in too few samples (the scatter bands, the regions cut out on the Corrections page). Inside that domain, <Ui>Points of the model</Ui> says which points the model sees, for the EEM and for the absorbance separately:</p>
<ul>
<li><Ui>All the data</Ui>: every point.</li>
<li><Ui>Evenly spread</Ui>: a share of the points, at wavelengths evenly spread along each axis. You give the share (<Ui>Share of the points kept (%)</Ui>); the page says how many points that is and how far apart they are on average, in nm.</li>
<li><Ui>Where the samples bend</Ui>: the same share, placed closer where the samples bend (peaks, shoulders, edges) and further apart where they are flat. See the next section.</li>
<li><Ui>Automatic</Ui> (the default): all the data when they are at most 500 points of the EEM (250 wavelengths of the absorbance), else 500 points (250) where the samples bend. That is about the size of the 10 nm grid of earlier versions on a real EEM, so a fit takes about as long as it did.</li>
</ul>
<p>The points are <b>taken</b> from the data, never averaged: averaging neighbours would shrink the noise and break the measurement error model of page 4. They stay a grid: a set of emission wavelengths times a set of excitation wavelengths, at the pixels of the domain, so that the classes can still be drawn as pictures, the tensor-product basis can still be built, and a saved model can still be applied to new samples.</p>
<p><b>How long a fit takes</b> grows with the values the sampler sees (samples times points), the classes and the iterations, so all the data can be slow. The page estimates it under <Ui>A fit may take</Ui>, from the earlier fits of this project when there are any (otherwise from reference fits; your computer may be faster or slower), and says so when it is longer than two hours, or than a night. Nothing stops you from fitting all the data. The EEM may also have at most 2 500 points with the basis on the grid, 8 000 with the tensor-product basis (step 3), because the basis needs a matrix of that size.</p>
<h2>Where the samples bend</h2>
<p>With a share of the points, the question is which points lose the least. Between two kept wavelengths the model sees nothing, so the best points are those from which every sample could be redrawn most closely. Joining two kept points by a straight line misses the curve by an amount that grows with how sharply the curve bends between them and with the fifth power of their distance. The placement that makes the total error smallest for a given number of points puts the points with a density proportional to the fifth root of the bend (the <i>equidistribution</i> principle of de Boor). Here the bend of every sample is measured against its expected measurement error (the floor and the proportional part of page 4), so that a small but sharp peak counts as much as a large one; it is measured over the distance the share would give evenly, because detail finer than that cannot be kept anyway and would only show the noise. On the grid of an EEM this is done along each axis, with the bend averaged over the other axis, and the points are split between the two axes where they lose the least.</p>
<p>A quarter of the points is always spread evenly, so that no region is left without points, and the first and last wavelengths are kept. <Ui>Where the samples bend</Ui> shows the density along every axis (1 = evenly spread) with the wavelengths kept, and <Ui>The points of the model over the mean EEM</Ui> shows the points themselves. The places with many samples that differ only in their level need few points: what costs a point is a bend, not a difference between samples.</p>
<p>The kernel of the basis (step 3) is chosen on all the data in the ranges, whichever points are kept: the kernel describes the data, the points only decide where the model looks. The functions are computed with the quadrature weights of the points kept (their spacing), so the share of the prior variance a basis keeps does not depend on how dense the points are. Models fitted before version 1.3.0 took a point every so many nm; read back, they keep those spacings (<Ui>Spacings (earlier version)</Ui>), and they are fitted again exactly as before.</p>
<h2>The basis</h2>
<p>Every class is a combination of smooth functions: the eigenfunctions of a Gaussian process, a random smooth surface whose <b>kernel</b> says how alike two points are. The kernel has a shape and one <b>length-scale</b> per axis: shorter length-scales follow narrower bands but need more functions. Four shapes are offered: <i>squared exponential</i> (infinitely smooth), <i>Matern 5/2</i> (twice differentiable), <i>Matern 3/2</i> (once) and <i>exponential</i> (continuous but rough).</p>
<h2>What the data choose, and how to override it</h2>
<p>By default the data choose the basis of the EEM and, separately, of the absorbance (<Ui>Chosen from the data</Ui>, <Ui>Fitted to the data</Ui>, <Ui>By the truncation rule</Ui> in the card <Ui>Kernel, length-scales and size</Ui>):</p>
<ul>
<li><b>Kernel and length-scales.</b> Each kernel is tried with the length-scales under which the measured samples are most likely (their <i>marginal likelihood</i>, with an amplitude and a noise level fitted alongside), and the kernel with the highest likelihood is kept. The samples are taken as they are, not centred, because the model has no mean function: the basis must carry the curves themselves. Each sample counts on the points it has: a sample with a region cut out, or with scatter removed where the others have data, still counts on the rest. The search runs on at most 400 of the points, between the spacing of the points and twice the width of the axis.</li>
<li><b>Number of functions.</b> The fewest functions that leave out at most a share delta of the prior variance (<Ui>Share of the prior variance left out (delta)</Ui>, 0.001 by default). That share has a meaning: for a fixed kernel it is the expected squared error that cutting the basis makes in a class, relative to the expected squared size of the class, and no other basis of the same size does better. It is an error of the prior, not a bound on the error of a fitted class. <Ui>The largest number of basis functions of the EEM</Ui> still caps it, because every function makes a fit slower.</li>
</ul>
<p>The same result gives the size of that error in the units of the data: the fitted amplitude of the kernel times the share left out. When it is larger than the noise the data show (also fitted), cutting the basis would put structure into what the model reads as noise, so the page offers a smaller share for that measurement, in one click; nothing changes unless you take it. Clean absorbance spectra often need it, because their noise is tiny next to their size.</p>
<p><Ui>What the data chose</Ui> says what was chosen and why: the kernel and how much better it fits than the next one (a difference of a few units of log-likelihood is small, tens are large), the length-scales, the number of functions and the share of the prior variance they leave out, and every candidate. Each choice can be given instead: a kernel in <Ui>Kernel</Ui>, <Ui>Given</Ui> length-scales, or a <Ui>Given</Ui> number of functions. <Ui>Keep these as given values</Ui> keeps what was chosen, so that it no longer moves when the samples change.</p>
<h2>Seeing the choice</h2>
<p>Under each measurement, <Ui>What the data chose</Ui> has five views, so that the choice can be judged by eye and not only taken. Every change of a setting draws them again, so you can try a kernel, a length-scale or a number of functions and watch what changes.</p>
<ul>
<li><Ui>Kernels</Ui>: how far each candidate kernel falls below the best in log-likelihood (0 = the best, the kernel used unless one is given). When the kernel and its length-scales are given only that one is fitted.</li>
<li><Ui>Semivariogram</Ui>: half the mean squared difference between the values of a sample at two points, against their distance along each axis (the dots), and what each kernel, with its fitted values, expects (the curves). The curve that follows the dots describes the data best: its starting height is the noise, its level the size of the curves, the distance at which it levels off the length-scale.</li>
<li><Ui>Draws</Ui>: draws of the fitted Gaussian process in the basis that will be used, next to the smallest, a middle and the largest sample. They should be as smooth, or as rough, as the samples. They vary around zero because the process has no mean, and a class is the exponential of such a sum with its own weights, so compare their texture, not their level.</li>
<li><Ui>Truncation</Ui>: the share of the prior variance the first functions leave out, against their number, on a log scale. The dashed line is delta, the dotted line the noise level (below it, what is left out is smaller than the noise the data show), the diamond the basis used.</li>
<li><Ui>Residuals</Ui>: for every sample, what the basis cannot represent (the root mean square left after the best combination of the functions), divided by the noise the kernel fit found. About 1 means the basis resolves the sample; samples above 1.5 are marked. With given values the noise is the one those values leave: a rough kernel with short length-scales takes most of the noise as signal, and then the basis looks far too small for that process, as it is.</li>
</ul>
<p>With fewer than 4 samples with data the choice would rest on too little: the default kernel (squared exponential) and the default length-scales are used, and the page says so. A length-scale at the end of the range searched means the data say little about it; give it if you know better. The basis is chosen from the same samples the model is then fitted to (an empirical-Bayes choice), so it is part of what the data decide.</p>
<p>Two bases are offered in step 3, under <Ui>Basis of the EEM</Ui>. <Ui>Gaussian process on the grid</Ui> computes the functions on the points of the grid. <Ui>Tensor product (emission x excitation)</Ui> multiplies smooth functions along the emission by smooth functions along the excitation and turns them into the functions of the same kernel on the points of your EEM; it gives nearly the same basis as the first, but it is computed from the two axes, so the grid may be denser. A denser grid still makes every fit slower, in proportion to the points. A basis from a functional PCA of the samples is not offered: its functions are close to zero where the samples have little light, which would hold every class to the same value there, and it would use the data twice.</p>
<h2>Does the basis resolve the data?</h2>
<p>The table <Ui>Does the basis resolve the data?</Ui> of step 3 projects every sample on the basis and compares what is left with the noise the priors expect. A ratio near the expected value means the basis resolves the data (<Ui>resolves the data</Ui>). A larger ratio (<Ui>too smooth for the data</Ui>) means the narrowest band cannot be followed: part of the signal would then be read as proportional noise, and the coefficient of variation would be overestimated. Shorten the length-scales or allow more basis functions. Where there is too little signal for the comparison the check says so and passes no verdict.</p>
<h2>When the basis stops at its largest number of functions</h2>
<p>When the number of functions the truncation rule asks for is larger than the largest number allowed, step 3 says how many are needed and offers a button to raise <Ui>The largest number of basis functions of the EEM</Ui> to that number (at most 120 for the EEM). More functions make the fit slower, roughly in proportion; the alternatives are to give longer length-scales, which smooth the classes, or a larger share delta. The change is never made without you: the button only fills in the setting.</p>
<h2>The first basis functions</h2>
<p><Ui>The first basis functions</Ui> in step 3 draws the smoothest six functions of the EEM (and of the absorbance), each scaled by its prior standard deviation, with the share of the prior variance it carries. A class is the exponential of a weighted sum of all of them, so their size and detail show how fine a class can be.</p>`),

  page('sampler', 'clock-three', 'Fitting and its checks', 'Presets, how long a fit takes, convergence',
`<p class="lead">The posterior is sampled by Stan with several chains that start from different points. Their agreement is the check that the sampler found the posterior.</p>
<h2>The Stan engine</h2>
<p>The first fit needs <Ui>The Stan engine</Ui>: <Ui>Prepare the Stan engine</Ui> downloads it once into the add-on’s own folder (when the add-on Multimodal latent factors already has one, that one is used and nothing is downloaded). <Ui>Remove the Stan engine</Ui> frees the space; an engine shared with the other add-on is not removed from here.</p>
<h2>How long</h2>
<p><Ui>Quick look</Ui> takes minutes on a few dozen samples and is meant to try the settings; <Ui>Standard</Ui> is what the checks expect; <Ui>Thorough</Ui> is for a run that did not pass. A fit with many samples, classes or points can take hours; step 2 and the card <Ui>What will be fitted</Ui> of step 5 estimate how long (<Ui>A fit may take</Ui>). The bar under <Ui>Fit the model</Ui> in step 5 shows the progress (on the other steps it is shown at the top); you can leave the page meanwhile, and <Ui>Cancel the fit</Ui> stops the sampler and saves nothing.</p>
<h2>The checks</h2>
<p>Step 8, tab <Ui>Convergence</Ui>, gives the verdict and the numbers behind it:</p>
<ul>
<li><b>R-hat</b> compares the chains: at most 1.01 means they agree.</li>
<li><b>Effective sample size</b> (bulk and tail): how many independent draws the chains are worth; below 100 intervals are rough, 400 is wanted for final results.</li>
<li><b>Divergent transitions</b>: the sampler met a region it could not explore. Raise the <Ui>Target acceptance rate</Ui> (0.95, 0.99) under <Ui>Advanced</Ui> in step 4.</li>
<li><b>Largest tree depth</b>: many iterations there mean the sampler is slow, often because classes trade off along the feasible set.</li>
<li><b>E-BFMI</b> below 0.3: the scale of the posterior is explored poorly.</li>
</ul>
<p>The same tab says whether the <b>chains agree</b> on every class: the mean shape of each class is computed chain by chain, after the classes are aligned across the draws, and the chains are compared by their congruence (1 = the same shape). Below 0.95 the chains sat on different solutions for that class: R-hat is then high too, and the class is an average of several shapes.</p>
<p>The tab <Ui>Versions</Ui> lists what made the fit: the versions of the add-on, FluoViz, the packages mblfplus and bfp, CmdStan, cmdstanpy, numpy and Python, and the seed. They are stored with the result and written into the methods paragraph (page 12).</p>
<h2>When a fit fails</h2>
<p>The message says what went wrong in words, then the last line of the technical report, and where the full report is kept (a file in the add-on’s data folder; the last ten failures are kept). Send that file with a question about the failure.</p>
<Callout kind="warning">Do not interpret the classes of a fit that did not pass its checks: fit again, longer or with other settings.</Callout>`),

  page('results', 'chart-line', 'Reading the results', 'The seven tabs and the variables the model publishes',
`<p class="lead">A fitted model is stored with the project as <i>mblfplus-1</i>, <i>mblfplus-2</i> …; the bar at the top opens an earlier one, and <Ui>Fit again with the same settings</Ui> refits it on the current data. <Ui>Put the settings of this model in steps 1 to 4</Ui> starts a new fit from it. Step 6 shows the model in five tabs:</p>
<ul>
<li><b><Ui>Classes</Ui></b>: how many classes the data use (page 10); every class as its mean contribution to the samples (shape times mean score, in the units of the data), with the 5 % and 95 % pictures; its share of the fluorescence and its share of the class sizes; for BFP its emission and excitation spectra, apparent quantum yield, slack with its verdict, and the deviation h (page 9); its absorbance spectrum. A class that may be empty is greyed out.</li>
<li><b><Ui>Scores</Ui></b>: the score of every class in every sample with its interval, <Ui>Download the scores (CSV)</Ui>, and the correlation between the classes (page 10).</li>
<li><b><Ui>Covariates</Ui></b> (when there are any): the ratio of the scores between the 10th and the 90th percentile of each covariate, the feasible range beside it with the intervals of its bounds, what sets the interval (page 5), the probability of an increase, and the change per unit.</li>
<li><b><Ui>Measurement error</Ui></b>: page 4.</li>
<li><b><Ui>Samples</Ui></b>: the samples the model finds most surprising first (the ten with the lowest held-out log density per measured value, with their Pareto k; without the leave-one-out, the ten with the largest misfit), a table of all the samples with their held-out density, Pareto k, misfit and scores (sortable; click a row), and for the chosen sample its data, the fitted EEM, the residual and each class’s part.</li>
</ul>
<p>Step 7 predicts one measurement from the other and scores the samples not in the fit (page 15); step 8 holds the checks (page 7, the leave-one-out of page 11, the basis of page 6, the stability of page 11 and the versions); step 9 the use of the model (page 12).</p>
<p>Every chart and picture carries the caveats of the result into its exports: a line in the PNG, the notes file beside the CSV, the caption of .rds and .fig.</p>
<p>The box <Ui>What this cannot tell you</Ui> under the tabs of step 6 lists what the result does not say.</p>
<h2>Variables</h2>
<p>The scores are published as variables of the samples, so they appear in the Plots page and in every selector: <i>mblfplus_c1</i>, <i>mblfplus_c2</i> … for the fluorescent classes, <i>mblfplus_d1</i> … for the dark classes, each with its posterior standard deviation as <i>mblfplus_c1_sd</i> …, and <i>mblfplus_misfit</i>, the misfit of the EEM of every sample (with the absorbance also <i>mblfplus_misfit_abs</i>). The misfit is in-sample: optimistic for new samples. With the leave-one-out (page 11) the model also publishes <i>mblfplus_loo</i>, how typical every sample is when it is left out (its held-out log density per measured value: low = surprising), and <i>mblfplus_pareto_k</i>, how much the model changes without it. Every variable has its units: the score of a fluorescent class is in the units of the EEM, that of a dark class in absorbance units, the misfit is a ratio, the held-out density is in nats per measured value of the rescaled data.</p>`),

  page('bfp', 'flask', 'BFP: the slack and the deviation h', 'Is a class one fluorophore? Does Kasha’s rule hold?',
`<p class="lead">Two optional parts of BFP measure how far a class departs from the simplest picture of one fluorophore. Both are switched on in step 4 and both are reported per class in step 6.</p>
<h2>The slack</h2>
<p>With the slack on, each class is its emission times its excitation spectrum plus a smooth surface, the slack, whose scale σ<sub>r</sub> has a half-normal prior (scale 0.25 by default, in step 4 under <Ui>BFP</Ui>). One fluorophore is a product of two spectra; a group of fluorophores that always come together, or a shape whose emission shifts with the excitation, is not. The page reads the share of the class the slack carries (its interval) and σ<sub>r</sub>:</p>
<ul>
<li><b>One fluorophore</b>: the 95 % end of the share is below 5 % and the median of σ<sub>r</sub> is below half its prior scale.</li>
<li><b>A group of fluorophores</b>: the 5 % end of the share is above 5 %, or the 5 % end of σ<sub>r</sub> is above a quarter of its prior scale. The page then suggests <Ui>Fit MvtBLF+ with these settings</Ui>, which keeps every other setting and switches to classes of free shape.</li>
<li><b>Undecided</b>: anything in between. A longer fit, or one class more or fewer, often decides it.</li>
</ul>
<p>The thresholds are conventions, not tests; the numbers behind them are shown beside the verdict.</p>
<h2>The deviation h from Kasha’s rule</h2>
<p>With the excitation linked to the absorbance, the excitation spectrum of a class is its absorbance spectrum (Kasha’s rule: the yield does not depend on the excitation wavelength). <Ui>Allow a deviation from Kasha’s rule (h)</Ui> relaxes this: the absorbance of each class becomes its excitation spectrum times exp(h), where h is a smooth curve over the absorbance wavelengths, one per class (not per sample), with a common scale σ<sub>h</sub> (half-normal prior, scale 0.25 by default). The tab <Ui>Classes</Ui> draws h with its 90 % band and gives its size (the root mean square over the wavelengths): 0.1 means about 10 %. An h near zero everywhere supports Kasha’s rule for the class; a band away from zero shows where it fails, for example where an absorbing part of the material does not pass its energy on to the fluorophore. Step 8 (tab <Ui>Convergence</Ui>) gives σ<sub>h</sub> against its prior.</p>
<p>The settings of both curves (their scales, numbers of basis functions and length-scales) are in step 4 under <Ui>BFP</Ui>.</p>`),

  page('sizes', 'chart-bar', 'How many classes the data use', 'Class sizes, empty classes and the correlation between classes',
`<p class="lead">Every class has a <b>size</b>: the typical level of its scores (a parameter of the model with a half-normal prior, <Ui>Prior of the class sizes</Ui> in step 4, under <Ui>Other priors</Ui>). The prior pulls the size of a class the data do not need towards zero.</p>
<h2>A class that may be empty</h2>
<p>The tab <Ui>Classes</Ui> gives each class its share of the sizes of its kind (fluorescent or dark), with its 90 % interval. When the 5 % end of that share is below 1 % the class <b>may be empty</b>: the data are described as well without it. Its card is greyed out and marked, its picture is drawn mostly from the prior and says nothing about the samples, and the sentence on top says how many classes the data use: <i>The data use 2 of the 3 fluorescent classes</i>. Fit again with fewer classes, or report only the others. The button <Ui>Cluster the samples on their class scores</Ui> leaves such a class out. A model with a single class of a kind never flags it.</p>
<h2>The correlation between the classes</h2>
<p>The log-scores of the classes are correlated (an LKJ prior on the correlation matrix, <Ui>LKJ shape</Ui> in step 4, under <Ui>Other priors</Ui>). The tab <Ui>Scores</Ui> shows the matrix: for every two classes the posterior mean, its 90 % interval and the probability that the correlation is above zero. A correlation near +1 (the page warns when the 5 % end is above 0.8) often means one material split in two classes: try one class fewer. A negative one means that one class tends to replace the other across the samples. The correlation is what is left beyond the covariates.</p>`),

  page('scan', 'chart-line', 'Choosing the number of classes and the model', 'The scan, elpd and Pareto k, what they can and cannot decide',
`<p class="lead">The card <Ui>How many classes, and which model</Ui>, at the end of step 4, fits the settings of steps 1 to 4 with several numbers of classes (<Ui>From (classes)</Ui>, <Ui>To (classes)</Ui>, at most 5), with MvtBLF+, BFP or both, and compares the fits on the data. Each fit is a whole fit of the length chosen in step 4, so a scan of three numbers of classes takes about three times as long as one fit; <Ui>Quick look</Ui> is usually enough to compare. The scan is kept with the project as its own result, <i>mblfplus-scan-1</i> …, with its own bar to open, rename or delete it.</p>
<h2>The leave-one-out: elpd</h2>
<p>After sampling, every sample is held out in turn, whole: the model predicts its EEM (and absorbance) from the others, and the log of that predictive density is its <b>held-out log density</b>. Summed over the samples it is the <b>elpd</b> (expected log predictive density), given with its standard error. Higher is better. It is computed by Pareto-smoothed importance sampling (PSIS-LOO), from the draws of the fit itself, so nothing is fitted again; the scores of the held-out sample are integrated by importance sampling. <b>p_loo</b> is how much the in-sample fit exceeds the held-out one: an effective number of parameters.</p>
<p>The elpd compares models of the <b>same samples and the same data settings</b> (grid, absorbance, covariates); it means nothing across data sets. Two fits are compared by their <b>difference</b> and the standard error of the paired difference over the samples: a difference smaller than about two standard errors is not clear.</p>
<h2>Pareto k</h2>
<p>Every sample gets a <b>Pareto k</b>: how far its held-out density rests on a few draws. Above 0.7 the importance sampling is unreliable for that sample: the model changes noticeably without it (it is influential or unusual), its held-out number is rough and the elpd somewhat optimistic. A few such samples are common with few samples; many of them make the comparison unreliable.</p>
<h2>The choice</h2>
<p>The scan gives the fit with the <b>highest elpd</b>, and then chooses by the <b>one-standard-error rule</b>: the simplest fit whose elpd is within one standard error of the best (fewer classes first; at the same number, BFP before MvtBLF+, since a product of two spectra is the narrower model). The chart shows every fit with its error bar (<Ui>Difference to the best</Ui> or the <Ui>elpd</Ui> itself); the star is the choice. A traffic-light list says what supports it: whether every fit passed its sampler checks, whether the next simpler model is clearly worse, whether the leave-one-out is reliable (Pareto k), whether every class of the choice is used (a class that may be empty in a larger model is itself a sign that fewer classes suffice, page 10), whether the chains agree, and, when asked, whether the classes come back with other seeds. <Ui>Fit this one</Ui> on a line puts its model and number of classes, with the settings that were scanned, in steps 1 to 4 and opens step 5: check the length of the sampling (<Ui>Standard</Ui> for results) and fit it. Step 8, tab <Ui>Stability</Ui>, shows the scan that is open next to the model.</p>
<h2>Stability across seeds</h2>
<p>With <Ui>Check the stability with more than one seed</Ui> every model is fitted again with other seeds (<Ui>Seeds per model</Ui>, 3 by default). The classes of each fit are matched to those of the first by their congruence (the Hungarian assignment, fluorescent and dark classes apart), and every class gets the smallest congruence with its match: 0.95 or more is the same shape in every fit, 0.85 to 0.95 a similar shape, below 0.85 not reproduced. This is the counterpart of the random starts of PARAFAC. It multiplies the time of the scan by the number of seeds.</p>
<h2>What the leave-one-out cannot decide</h2>
<p>All the solutions inside the feasible set of a non-negative factorisation (page 5) describe the data equally well, so they <b>predict equally well</b>: no elpd, however precise, can choose among them. The leave-one-out says whether a constraint or a class costs fit: whether BFP’s product of two spectra loses against MvtBLF+’s free shapes on these data, whether a third class predicts the samples better. It cannot say whether the classes are the right ones. The table gives the widest <b>feasible shear</b> of every fit: the share of the unit shape of one class that can move into another with no change in the fit (0 = unique; more than 1 when the scores of a class are near zero in some samples). Inside it the prior decides, and only designed experiments with known amounts (or the slack of BFP, page 9) speak to the classes themselves.</p>
<h2>The leave-one-out of a single fit</h2>
<p><Ui>Compute the leave-one-out (how well the model predicts every sample left out)</Ui>, in step 4, is on by default for every length of sampling: on the samples of the tests it costs about 1 % of the time of a quick fit (12 s against 16 min). It runs in the Stan engine after sampling, on at most 400 posterior draws with 32 importance draws per sample and draw. Its results are in step 8, tab <Ui>Leave-one-out</Ui> (elpd, p_loo, how many samples have a Pareto k above 0.7), in step 6, tab <Ui>Samples</Ui> (the most surprising samples) and in the variables <i>mblfplus_loo</i> and <i>mblfplus_pareto_k</i>. With it off, the tab <Ui>Samples</Ui> ranks the samples by their misfit, which is in-sample.</p>
<Callout kind="info">The held-out density takes the noise of every value at the basis fit of the sample’s own data (a plug-in), which makes it slightly optimistic; the same holds for every model compared, so the differences are fair.</Callout>`),

  page('use', 'share-alt', 'Using the result', 'Variables, clustering, downloads, the methods paragraph',
`<p class="lead">Step 9, <Ui>Use</Ui>, gathers what can be done with a fitted model outside its page.</p>
<h2>Variables</h2>
<p>The list of the variables the model publishes (page 8), with their units. They appear in every selector of the program under the title of the model.</p>
<h2>Clustering and plots</h2>
<p><Ui>Cluster the samples on their class scores</Ui> opens the clustering and classification page with the scores of the classes the data use already chosen as the variables. <Ui>Plot them</Ui> opens the Plots page.</p>
<h2>Downloads</h2>
<ul>
<li><b>Scores</b> (CSV): per sample and class, the median score and its 90 % interval.</li>
<li><b>Classes</b> (CSV in long format, or .npz arrays): the mean contribution of every class to every measurement with its 5 %, 50 % and 95 % values.</li>
<li><b>Spectra</b> (BFP, CSV or .npz): the emission and excitation spectra, the yields, the slack share and σ<sub>r</sub>, the deviation h.</li>
<li><b>Covariate effects</b> (CSV): the ratios, the feasible ranges with the intervals of their bounds, what sets each interval, the change per unit.</li>
<li><b>OpenFluor model file</b> (BFP, TXT): the median spectra of the classes in the format of the OpenFluor database (page 14).</li>
<li><b>Measurement error</b> (CSV), <b>Checks</b> (CSV, with the settings and the versions), <b>Fitted samples</b> (.npz or CSV: the data, fitted values and residual of every sample).</li>
<li><b>Posterior draws</b> (.zip): the fit as the package saves it (fit.json and fit.npz) with a README. In Python it is read back with <i>mblfplus.MvtBLFPlus.load</i> or <i>bfp.BFP.load</i> (the same versions of the packages, listed in versions.json). In R the arrays can be read with the packages jsonlite and RcppCNPy, or through reticulate; the R package itself reads only its own .rds files.</li>
</ul>
<p>Every file comes with a notes file: the units, what the numbers cannot say (the caveats of the result and of each variable) and the state of the data.</p>
<h2>The methods paragraph</h2>
<p>A paragraph for the methods section of a report or a paper: the data and how they were prepared, the model and its priors, the sampler and its checks, the versions and the seed, with references to published work. <Ui>Copy</Ui> puts it, with the references, on the clipboard. Read it before you paste it: it describes what was done, not why.</p>`),
  page('saved', 'files-landscapes-alt', 'Saved models and new samples', 'Keep a fit, apply it to new samples, and how typical they are',
`<p class="lead"><Ui>Save this model</Ui> in step 9 keeps the classes and the posterior of a fit as a <b>saved model</b>. It does not keep your data. On the <Ui>Saved models</Ui> page (<Ui>Apply a saved model</Ui>) you can apply it to new samples of this project or of another one. Nothing is fitted again: the classes stay those of the fit.</p>
<h2>What is kept</h2>
<p>200 draws of the posterior (thinned over the chains), the basis and the points of every measurement, the scale, how the absorbance was cleaned, and the covariates. A model is a few hundred kB to a few MB. FluoViz also keeps the data recipe of the project (corrections, masks, window), so that new samples are read exactly like the training samples.</p>
<p>The model is saved only if the training samples, scored through the saved model, give the scores the fit gave (a median ratio of at most 1.16, at most 1.65 for any score: the saved model averages over 200 draws, so small differences are expected). A fit that did not converge usually fails this check: fit again with longer sampling.</p>
<h2>What a new sample gets</h2>
<ul>
<li>The <b>score</b> of every class with its uncertainty and 90 % interval (<i>mblfplus_c1</i>, <i>mblfplus_c1_sd</i>, <i>mblfplus_c1_lo</i>, <i>mblfplus_c1_hi</i>). They come from the sample’s EEM and absorbance, averaged over the posterior of the fit.</li>
<li>The <b>misfit</b> of its EEM and absorbance: what the classes leave over.</li>
<li><b>How typical</b> it is: the probability of its measurements under the model, per measured value (<i>mblfplus_loo</i>). It is compared with the training samples that have the same measurements. <b>Inside</b> means at least the 5 % point of the training samples; <b>unusual</b> means between the 1 % and 5 % points; <b>outside</b> means below the 1 % point. With the limit at 99 %, only <i>outside</i> is reported as poorly described; at 95 %, <i>unusual</i> is too. When the fit has its leave-one-out, the training values are held out. Otherwise they are in-sample and a little too good, so new samples are called unusual a little too often.</li>
<li>With the absorbance: <i>mblfplus_abs_surprise</i>, how far the measured absorbance is from the absorbance the model predicts from the EEM alone (about 1 when they agree).</li>
</ul>
<p><Ui>Inspect</Ui> on the Saved models page shows a sample’s EEM, what the classes make of it, the residual and each class’s part, and its absorbance against the classes and against the prediction from the EEM.</p>
<h2>Covariates and missing measurements</h2>
<p>When the model has covariates, they are read from the metadata of the new samples (columns of the same name). A sample without them is still scored, from its measurements alone, with the covariates averaged over the training samples; its intervals are wider and the reasons say so. FluoViz reads the new samples with the data recipe, which needs every measurement the model uses: a model fitted with the absorbance can be applied only to samples that have a spectrum. On the result’s own page, the samples without one are scored from their EEM in step 7, tab <Ui>Samples not in the fit</Ui>.</p>
<h2>A chain of models</h2>
<p>The scores are variables like any other. An LDA, PLS-DA or clustering built on them can be saved too: applied to new samples, it scores them with this model first.</p>
<Callout kind="warning">The feasible set applies to new samples too: inside it the prior of the fit decides how the signal is shared between the classes. Compare the scores of new samples with those of the training samples of the same model, never with another model.</Callout>`),
  page('parafac', 'layer-group', 'Comparing with PARAFAC and OpenFluor', 'Are these the PARAFAC components? Tucker congruence with intervals',
`<p class="lead">BFP is a Bayesian PARAFAC, so the first question is often: are these the components a PARAFAC model finds? The card <Ui>Compare with a PARAFAC result</Ui> at the end of the tab <Ui>Classes</Ui> of step 6 answers it.</p>
<h2>What is compared</h2>
<p>Choose a PARAFAC model of the project, or paste a table of component spectra (an OpenFluor model file, or the loadings CSV of the PARAFAC page). For BFP, the emission spectrum and the excitation spectrum of every class are compared with those of every component by the <b>Tucker congruence</b> (1 = the same shape). For MvtBLF+, whose classes are surfaces of free shape, the whole surface is compared with the product of the component’s two spectra; this is stricter than comparing each spectrum.</p>
<p>The congruence is computed for every posterior draw, so each number comes with its 90 % interval. Classes and components are paired one to one (the Hungarian method). A pair is called <b>the same</b> when the median of its congruence (for BFP, the smaller of the emission and excitation congruences) is 0.95 or above, <b>similar</b> from 0.85, and <b>different</b> below. The sentence below the table says whether the spectra were read at the same wavelengths or interpolated, and over which range.</p>
<h2>OpenFluor</h2>
<p>For BFP, <Ui>Download for OpenFluor (TXT)</Ui> writes the posterior median emission and excitation spectra of the classes that are not empty, in the same format as the PARAFAC page. The file has no place for the credible bands; download the spectra (step 9) for those. The same file is among the downloads of step 9. A match in OpenFluor uses the medians only, so a match just below a limit may still be within the bands.</p>`),

  page('predict', 'arrows-h', 'Predicting one measurement from the other', 'Absorbance from the EEM, the left-out samples, samples without a spectrum',
`<p class="lead">The classes link the two measurements: a class with a score has both its fluorescence and its absorbance. So the model can predict a sample’s absorbance from its EEM alone, or its EEM from its absorbance, and compare the prediction with the measured one. This is step 7.</p>
<h2>One measurement from the other</h2>
<p>In the tab <Ui>One measurement from the other</Ui>, choose a sample and <Ui>The absorbance from the EEM</Ui> or <Ui>The EEM from the absorbance</Ui> (the button <Ui>Predict the absorbance of this sample from its EEM (step 7)</Ui> in the tab Samples of step 6 opens it for the sample shown). For the absorbance the chart shows the absorbance predicted from the EEM (and the covariates) with its 90 % band, the measured spectrum, and below it the residual (measured minus predicted). A sentence gives the root mean square of the standardised residual (about 1 when they agree) and the share of wavelengths outside the band (about 10 % expected).</p>
<p>A measured spectrum far outside the band can point to an <b>inner-filter problem</b>, such as a spectrum measured on another dilution or a wrong path length. It can also point to <b>something that absorbs without fluorescing</b> that the training samples did not have. The comparison is in-sample (the fit saw the spectrum), and the wavelengths are not independent: use it to compare samples, not as a test. The variable <i>mblfplus_abs_surprise</i> gives the same number for every sample.</p>
<p>The EEM predicted from the absorbance is shown as pictures: <Ui>Predicted</Ui>, <Ui>Measured</Ui>, <Ui>Measured - predicted</Ui> and the ends of the band. The absorbance fixes the scores only as far as the absorbance spectra of the classes differ, so this band is usually wide.</p>
<h2>The samples not in the fit</h2>
<p>In the tab <Ui>Samples not in the fit</Ui>, the samples of the project that are not in the fit are scored against it, as new samples would be. These are the excluded samples and those left out because they lack the absorbance or a covariate. You see their scores with intervals, where they lie among the samples of the fit, and whether they are inside, unusual or outside.</p>
<h2>Samples without an absorbance spectrum</h2>
<p>A fit with the absorbance leaves out the samples without a spectrum, unless <Ui>Use samples that lack the absorbance</Ui> is on. They then help fit the classes through their EEM, and their own scores come from the EEM alone, with wider intervals. The scores of dark classes, which are seen only in the absorbance, then come from the correlation between the classes and the prior.</p>`),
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
