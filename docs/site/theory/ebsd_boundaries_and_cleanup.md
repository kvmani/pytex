# EBSD Grain Boundaries And Cleanup Foundations

This note describes grain-boundary extraction and small-grain cleanup on EBSD neighbour graphs.

## Boundary Extraction

PyTex defines grain-boundary segments from same-phase neighbour pairs whose grain labels differ. Each segment records endpoint indices, grain ids, midpoint, and the misorientation across that local boundary. A symmetry-aware segmentation reduces each boundary angle using the phase shared by its two points. For example, a 96° rotation about a cubic fourfold axis reduces to 6°. The corresponding rotation in a triclinic phase is 96°.

Segment lengths are the lengths of the cell faces the two points share, so that summed lengths
measure boundary length rather than neighbour count. On a rectangular grid with steps $\Delta x$
and $\Delta y$ a row neighbour shares a face of length $\Delta y$ and a column neighbour one of
length $\Delta x$; a diagonal neighbour under 8-connectivity touches only at a corner and
contributes zero length while still recording the adjacency and its misorientation. On a staggered
hexagonal grid the faces of the Voronoi cell are $(\Delta y^2 - \Delta x^2/4)/\Delta y$ for a
same-row neighbour and $\tfrac{1}{2}\Delta x\sqrt{1 + \Delta x^2/(4\Delta y^2)}$ for an
adjacent-row neighbour, both equal to the hexagon side $\Delta x/\sqrt{3}$ when
$\Delta y = \tfrac{\sqrt{3}}{2}\Delta x$. A map without a declared lattice has no cell model, and
the centre distance stands in for the face length.

The high-angle cutoff is inclusive, with a tolerance of $10^{-10}$ degrees for numerical round-off. The minimum angle used to filter segments has the same tolerance. The boundary network, workbench overlay, and length summaries use the same high-angle classification.

## Grain Graph Aggregation

PyTex can aggregate the boundary network into a grain graph by grouping boundary segments with the same unordered grain pair. Each grain-graph edge records total shared boundary length, mean boundary misorientation, and the fraction of contributing segments classified as high-angle.

## Cleanup Rule

Small-grain cleanup selects the smallest grain below the size threshold that shares a same-phase neighbour edge with another grain. Equal-size candidates are selected in grain-id order. The target is chosen by:

1. highest count of shared same-phase neighbour pairs,
2. lowest mean boundary misorientation, reduced by the shared phase symmetry when the segmentation is symmetry-aware,
3. lowest grain id as a final deterministic tie-breaker.

Mean angles within $10^{-10}$ degrees of the minimum tie on grain id. In a cubic phase, two equally connected targets 20° and 95° about a fourfold axis from the source have reduced angles of 20° and 5°. The second target wins in symmetry-aware mode. The first target wins in raw-angle mode or in a triclinic phase. A higher shared contact count takes precedence over this angular comparison.

Grains without a same-phase neighbour remain in the result. This includes grains bounded only by other phases or isolated by scan gaps. By default cleanup continues while any eligible small grain remains. Each successful merge reduces the grain count by one. `until_stable=False` performs at most one merge and `max_iterations` caps the number of successful merges. The rule uses the segmentation's first-shell topology and can absorb adjacent grains separated by an angle above the original segmentation cutoff.

## Majority Smoothing

On a regular rectangular grid, `majority_smoothed` lets same-phase neighbours vote on each pixel's label. Each sweep reads the previous labels. A pixel takes the most frequent label when it reaches the vote threshold. If a bridge pixel changes label, the former grain can split. After the final sweep, each connected component of a label becomes a separate grain for size and area calculations. The connectivity used to count components is the same as the connectivity used for voting. Scans with missing grid positions use graph-backed segmentation, while majority smoothing requires a complete regular grid.

## Current Limits

- No graph simplification or boundary clustering is implemented yet.
- No curvature, length, or boundary-plane attributes are computed yet.
- Confidence scores are outside the cleanup rule.
