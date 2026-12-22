# Treatment: removals and dose series

An optional, experimental add-on of FluoViz (1.3.2 or newer) with two pages in the group *Experimental methods*.

**Removals.** Choose the variable that tells the samples before a step from those after it, and the variable that pairs them. The page gives the removal of every read-out you pick: peaks, regions, components of a PARAFAC model, absorbance, points and boxes of your own, any numeric variable. Each has its mean over the pairs with a 95 % interval. With a PARAFAC model the page also shows what each peak or region is made of, and how far that damps or reverses the difference between two of them.

**Dose series.** Choose the variable with the dose of carbon. The page draws the fraction of every read-out that remains, fits a curve with its band, and gives the dose for the removal you state with its interval. The apparent Freundlich isotherm is an extra: it is fitted against the dose, and the usual log-log line is drawn beside it.

Every chart and CSV carries the limits of its numbers. The Help guide *Treatment* explains them and lists the literature.
