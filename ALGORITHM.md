# flash-ph: Algorithm Design and Theory

## 1. Background: Vietoris-Rips Persistent Homology

Given a point cloud $X = \{x_1, \dots, x_n\} \subset \mathbb{R}^d$ and a threshold $\varepsilon > 0$, the **Vietoris-Rips complex** $\mathrm{VR}(X, \varepsilon)$ is the simplicial complex where a $k$-simplex $[v_0, \dots, v_k]$ is included iff all pairwise distances $d(v_i, v_j) < \varepsilon$. This strict cutoff excludes edges at exactly $\varepsilon$. Ripser uses an inclusive cutoff.

**Persistent homology** tracks how homology groups $H_k$ change as $\varepsilon$ increases from 0 to some maximum threshold. Each topological feature (connected component, loop, void) is born at some $\varepsilon_b$ and dies at $\varepsilon_d$, recorded as a bar $(b, d)$ in the **persistence diagram**.

- **H0**: connected components. Born when a vertex appears, dies when two components merge.
- **H1**: loops/tunnels. Born when a cycle forms that doesn't bound a filled region.
- **H2**: voids/cavities. Born when a void is enclosed.

### Computational Complexity

The naive approach builds the full filtration (all simplices ordered by diameter) and applies the **persistence algorithm** — essentially column reduction on the boundary matrix. For $n$ points:

- Number of edges: $\binom{n}{2} = O(n^2)$
- Number of triangles: $\binom{n}{3} = O(n^3)$
- Number of tetrahedra: $\binom{n}{4} = O(n^4)$
- Reduction work also depends on the number of pivot collisions and the growth of column supports. Clique counts alone do not bound the cost per column.

This is why persistent homology is expensive. The art is in **never building most of this**.

## 2. Ripser's Key Insights (What We Build On)

Ripser (Bauer, 2021) introduced three optimizations that made Rips persistence practical:

### 2.1 Cohomology Instead of Homology

The persistence algorithm can be run on the **coboundary** matrix (cohomology) instead of the boundary matrix (homology). The algebraic result is identical (persistence diagrams match), but the computational structure differs:

- **Homology H1**: reduces over triangle columns (cofacets of edges). There are $T$ triangles.
- **Cohomology H1**: reduces over edge columns (faces of triangles). There are $E$ edges.

Since $T \gg E$ in typical Rips complexes (e.g., $T = 354K$ vs $E = 33K$ for a 1024-point O(3) dataset), cohomology processes far fewer columns.

**The pivot convention reverses**: in cohomology, the pivot is the **smallest** element (lowest filtration cofacet), not the largest. This is the dual of the standard homology reduction.

### 2.2 Apparent Pairs (~98% of Columns)

An edge $e$ and triangle $t$ form an **apparent pair** when both conditions hold.

1. $t$ is the earliest cofacet of $e$ under the full simplex order.
2. $e$ is the latest facet of $t$ under the same order.

If both conditions hold, $e$ and $t$ form a persistence pair without any column reduction — we know immediately that $e$ creates a cycle at birth and $t$ fills it at death.

In practice, **~98% of edges** in a Rips complex are apparent pairs. Only ~2% require actual column reduction. This is why ripser is fast: it avoids almost all matrix algebra.

### 2.3 Edge Collapse

Before column reduction, the complex can be simplified by **edge collapse**: removing edges that provably don't affect persistence. giotto-ph implements this as a preprocessing step that can reduce the edge count by 66-86%.

## 3. flash-ph Pipeline: GPU Acceleration

The automatic CUDA pipeline enumerates and sorts the edges on the GPU. H1 requests then keep only the few triangles that can end a class and reduce a small matrix on the CPU. H1 + H2 requests collapse edges on the GPU and use giotto-ph. Explicit GPU queries use the original graph and the sparse column operations described in Section 8.

```
                    ┌──────────────────────────────────┐
                    │        Point Cloud (GPU)         │
                    └────────────────┬─────────────────┘
                                     │
                    ┌────────────────▼─────────────────┐
         Stage 1    │   Boxes, then 32 × 32 tiles      │  far tiles skipped
                    │   threshold: dist < ε            │  sparse output
                    │   → edges, neighbour lists       │
                    └───────┬──────────────────┬───────┘
                         H1 │                  │ H1 + H2
          ┌─────────────────▼───────┐  ┌───────▼─────────────────┐
 Stage 3  │ Links of all edges      │  │ Borůvka forest → H0     │  Stage 2
          │ → critical triangles    │  │ Triton Edge Collapse    │  Stage 4
          └─────────────────┬───────┘  └───────┬─────────────────┘
          ┌─────────────────▼───────┐  ┌───────▼─────────────────┐
          │ Small matrix (CPU)      │  │ giotto-ph (CPU)         │
          │ → H0, H1 diagrams       │  │ → H1, H2 diagrams       │
          └─────────────────────────┘  └─────────────────────────┘
```

### Stage 1: Edges from Tiles

Points are cut into blocks of 32. A tile is a pair of blocks with its
$32 \times 32$ pairs of points, and one Triton program handles one tile. One pass
screens each tile. Only pairs that pass are computed again, exactly.

1. **Boxes.** With more than 32,768 tiles, the points are first sorted along a
   Z-curve through their five widest axes. One program compares the bounding boxes
   of $32 \times 32$ pairs of blocks. The gap between two boxes is at most each
   distance between their points, and it has the same relative rounding error.
   Tiles whose gap exceeds $\varepsilon$ by more than that are never visited. For 200,000 points in
   the unit square and $\varepsilon = 0.012$, 80 thousand of 19.5 million remain.
2. **Bits.** Squared distances are summed in float32. Each pair gets a bit unless
   its square exceeds $\varepsilon^2$ by more than the rounding error. A tile
   stores 32 words and the number of bits per row and column. Empty tiles are
   dropped. The pairs that must be edges are checked against the edge budget and
   the index range before any edge is written, and the final edges once more. If
   more than $2^{24}$ pairs are too close to $\varepsilon$ for float32, float64 sums
   decide the bits, so that such pairs cannot outnumber the edges by far.
3. **Edges.** Prefix sums of the counts give each tile its place in the output, and
   a second program expands the bits. The order is always the same, and no output
   size has to be guessed.
4. **Lengths.** Float64 sums over the marked pairs decide which of them are edges
   and give the lengths (Section 8).

Pair queries, matrix export and H1 + H2 name the points as in the input. They sort
the edges by length, then colex, and store a CSR adjacency with neighbours sorted
by vertex index.

**Neighbour lists for automatic H1.** Stage 3 needs the neighbours of each point by
index and by edge rank. Diagrams do not depend on the names of the points, so the
spatial order stays. Only the lengths are sorted globally. The counts of a row,
added up over the tiles of its block, give the position of every entry in the lists
by index. Each list is then sorted by rank on its own, in the registers of one
program with up to 4,096 lanes. If a point has more neighbours, one global sort
replaces this. Neighbours in space are close in memory, so most
accesses are local. For 9 million edges this takes 10 ms on an A40. Two global
sorts of the 18 million entries took 45 ms.

### Stage 2: Borůvka spanning forest and H0 pairs

Diagram queries on graphs of up to 524,288 edges copy the ranked edges to the host
and run Kruskal's algorithm there. Ranks are unique, so the forest is the same.
Larger graphs and CUDA pair queries use the device algorithm below.
Automatic H1 requests only pass on edges that close no triangle when they
enter (Stage 3). All forest edges are among them.

Each component nominates its lowest-ranked crossing edge. Unique ranks
make the distinct nominations a forest. In any proposed cycle, the
highest-ranked edge would have a lower-ranked alternative at each endpoint.

Several nominated edges may try to merge the same higher-numbered root
into different lower roots. A minimum reduction accepts one target at a
time. After pointer jumping, the algorithm retries any nominated edges
whose endpoints still differ. Only after all nominated edges have been
contracted does the next selection round begin. Each active component
merges with at least one other component, giving $O(\log n)$ selection
rounds. Contraction within a round can take multiple passes. The algorithm
stops when one component remains or no edge crosses between components.

For the H0 diagram, each forest edge contributes a finite death and each
surviving component an infinite interval. Pair queries also need the
identity of the dying vertex. The elder rule keeps the smallest vertex
of each merged component. CPU queries replay the forest in rank order.

CUDA pair queries split the sorted forest edges into progressively
smaller ranges. At each level the endpoints represent the oldest vertices
after all edges before their range. Contracting the left half updates the
endpoints in the right half only. A distinct offset per range lets these
contractions run together. At singleton ranges the larger representative
dies at that edge. If every larger endpoint is distinct, the algorithm
can assign those deaths directly.

### Stage 3: H1 from Critical Triangles (Automatic CUDA Diagrams)

**Which triangles matter.** The link of edge $ab$ is the graph of the common
neighbours of $a$ and $b$ by earlier edges, joined by the earlier edges among
them. A vertex $x$ of the link is a triangle $abx$ with last edge $ab$. It
enters at the same value as $ab$.

1. **Empty link.** $ab$ joins two components or starts an H1 class.
2. **First triangle.** Otherwise $ab$ is paired with $abx$ for one vertex $x$ of
   the link. Any vertex will do. This pair has length zero. In every later boundary,
   $\partial(abx)$ replaces $ab$ by the earlier edges $ax + xb$.
3. **Same component.** If edge $xy$ is in the link, tetrahedron $abxy$ gives
   $\partial(aby) = \partial(abx) + \partial(axy) + \partial(bxy)$. The last two
   triangles come before $ab$. Along a path in the link, the same follows for
   every vertex of a component, so their triangles end nothing.
4. **Further components.** One critical triangle for each component without $x$
   may end a class.

Rule 3 is Theorem 4.1 of Koyama, Mémoli, Robins and Turner
([arXiv:2307.16333](https://arxiv.org/abs/2307.16333)). The CPU programs PCPH and
ASAph use it as well. It needs a total order of the edges, but no metric. Ties
are broken by edge rank.

**Searching the links in lists.** One Triton program per edge finds the components.
Its lanes hold the earlier neighbours of the end that has fewer of them, nearest
first. The search starts at the vertex $x$ whose longer edge to $a$ or $b$ is
shortest. It usually sees most of the link, so few steps are needed. Edges are
grouped by list length, from 32 to 16,384 lanes, and follow the order of the tiles
within a group.

Each step looks up the ranks of the edges between one vertex and all lanes. The bits
of the tiles serve as an index: a table names the tile of any two blocks, the tile
has the neighbours of a point among 32 others as a mask, and counting the bits before
the wanted one gives its position in the neighbour list. These three reads replace a
binary search with up to eleven. For the ring of 11 atoms below, the kernels need 12
instead of 20 ms on an A40. The table takes 1 GiB for 524,288 points. Beyond that,
binary searches remain.

**Searching the links from coordinates.** Lists are read again for every edge, although
the edges at one point $a$ share most of what they need. With up to four coordinates
and at least $2^{20}$ edges, one program per point handles 32 of its edges $ab$ at a
time, together with 32 of its neighbours $x$. The coordinates of 32 neighbours serve
all 1,024 combinations from registers:

1. The first pass tests in float32 whether $x$ lies in the link of $ab$. If no $x$
   does, the link is empty. Otherwise the member $y$ closest to the middle of $ab$ is
   kept.
2. The second pass tests whether $y$ is joined to all other members. If so, the link
   is connected, and $aby$ is the first triangle.

Comparisons within the rounding error (Section 8) count against a decision. The edges
that are left go to the search in lists. For uniform points these are 3% in the
plane and 17% in space. For 200,000 points in the unit square with 9 million edges,
both together take 8 ms, and the search in lists alone 20 ms.

**Dense graphs.** Without a cutoff, links have up to $n - 2$ vertices, but almost
all are connected. For up to 32,768 points, rows of adjacency bits prove this
without lists. The edges are cut into ranges that each add 4% to the graph. For
an edge between graphs $G_0 \subset G_1$, common neighbours in $G_0$ are certain
members of the link, and every member is a common neighbour in $G_1$. If edges of
$G_0$ connect all possible members to one certain member through certain ones,
the link is connected. That takes a few operations on rows of $n / 32$ words.
A second pass repeats the test for the edges left over with exact rows, which it
derives from a matrix of edge ranks. Only the rest is searched.

For 2,500 points on a torus in $\mathbb{R}^4$ without a cutoff, there are 3.1
million edges and 2.6 billion triangles. The first pass leaves 0.2% of the edges
it tests, and 1,356 triangles are critical.

**The small matrix.** Rule 2 is applied to the boundaries of the critical triangles
until only births and forest edges are left. Each round takes three to six steps for
all entries at once, then equal entries cancel. Forest edges are paired in H0 and drop
out. This is the gradient flow of a discrete Morse function, as in the distilled
filtration of Koyama, Robins and Turner
([arXiv:2412.07805](https://arxiv.org/abs/2412.07805)). The result has a row per
critical triangle and a column per birth. For 29,339 conformations of a ring of 11
atoms with 2.5 million edges, that is 102,332 rows, 48,641 columns and 468,589 entries.

Pairs of births and triangles do not change if an earlier row or column is added to a
later one. The GPU does this with short rows and short columns in turn
(`kernels/pairing.py`). If a triangle has two births, the younger one is replaced by the
older one in all later triangles. If it has a single birth, that birth drops out of them.
If it is also the first triangle with its youngest birth, the two are a pair, and both
leave the matrix. Columns are treated in the same way, the latest birth first. Three to
eleven passes take 1 to 6 ms.

One CPU thread reduces what is left, the first triangle first. Each triangle ends the
youngest class that is left in its boundary. From then on, that birth stands for the sum
of the other ones there. Such a sum is expanded only when a triangle needs it, and stored
again in its simplified form, like a path in a union-find. If the sums get too long,
reduced rows are stored as bits instead. Matrices with at most 8,192 births and 131,072
entries skip the passes on the GPU.

**Stopping early.** Call an edge open if its link is empty. If all lengths differ,
the open edges form the relative neighbourhood graph. Only they join components or
start H1 classes. Koyama et al. count them to stop once all classes are dead. We
apply the same idea to a prefix of the filtration:

> If a prefix has no H1 class left, and every later open edge joins two components,
> then no class starts after it. Its H1 diagram is that of the whole filtration, and
> only these open edges still change H0.

An edge with a nonempty link maps H1 onto H1, so zero stays zero. An open edge that
joins two components adds no cycle. The second case matters in practice: the longest
open edges often join an outlier or a distant cluster. Whether a later open edge joins
components is decided by a union-find over all open edges.

For dense graphs on up to 32,768 points, no edge is listed or sorted before this is
known. This applies to more than 1.5 million edges that make up at least 1/16 of all
pairs.

1. Tiles fill a matrix with all lengths (Section 8).
2. The first prefix has about 24 edges per point, estimated from a sample of the
   lengths, or more if many lengths are equal. One program per point $a$ finds
   the open edges after it. It takes the nearest point $b$ that is left and drops
   every $c$ with $|bc| < |ac|$, because $b$ lies in the link of $ac$. An open edge is
   taken at both ends. In low dimension a point takes 3 to 5 others, in the
   high-dimensional clouds we tried 13 to 23. A test against all points then leaves
   the open edges.
3. Classes tend to die soon after the last open edge. So the prefix is extended to
   twice as many edges as there are up to it, unless leaving out the last $n/64$ open
   edges makes the prefix much shorter.
4. Only the edges of the prefix are listed, sorted and searched.

For 3,000 points on a sphere without a cutoff, that is 2% of 4.5 million edges.
On 32,000 points with 512 million pairs, H0 and H1 take 0.1 s on an A40.

If the condition fails, a longer prefix follows, and links and boundaries are kept. It
covers the last edge that starts a class. If the classes that are left started long
ago, H1 of 512 sampled points suggests its length. The Rips complex of a sample is a
part of that of all points, so a cycle that bounds in the sample at some length bounds
in the whole cloud as well. The last death in the sample is thus a bound for every
class it shows. All these guesses only choose the prefix. The result is always that of
the whole filtration.

Larger or sparser graphs with more than 2 million edges and 128 per point have complete
lists. They use the same rule to skip the links of later edges. With up to four
coordinates, one of the 32 nearest neighbours of $a$ almost always proves that a later
edge $ab$ is not open. A longer prefix only costs its additional edges here, so it grows
step by step if the sample gives no bound. For 200,000 points in the unit square with
100 million edges, H0 and H1 take 0.2 s.

If an edge has more than 16,384 earlier neighbours at both ends and no bit row
settles its link, H1 falls back to Stage 4.

### Stage 3b: H1 Simplex Pairs on the CPU

CPU pair queries list all triangles by intersecting the sorted neighbour lists of
each edge's ends, and sort them by their last edge and third vertex. For each edge
outside the forest, the first incident triangle is compared with the edge. If the
edge is its last one, the two are an apparent pair. The other columns are reduced
by cohomology in reverse filtration order, with sorted supports that are combined
by symmetric difference. Three int32 offsets per triangle limit their number to
$(2^{31}-1)/3$. Stored columns beyond 100 million entries raise `MemoryError`.

The standalone H1 apparent query can skip triangle enumeration. For a
fixed edge uv, find the first common neighbour w for which both uw and vw
rank below uv. This makes uv the last edge. The first qualifying w in
vertex order gives the earliest triangle in colex order for this edge.
The scan needs no spanning forest, since an edge with this witness cannot
be a forest edge. The CUDA simplex query runs the intersection to its
first match or exhaustion, with no fixed degree cap.

### Stage 4: Edge Collapse and giotto-ph Reduction (Automatic H1 + H2)

At time $t$, edge $uv$ is dominated if one common neighbour is adjacent to
every other common neighbour. While the edge stays dominated its insertion
can be postponed without changing persistence. An edge that stays dominated
from its insertion onward can be deleted.

giotto-ph applies this rule serially. The Triton kernel instead takes
blocks of descending edge rank. The first pass uses about 64 blocks per
graph, of at least 1,024 edges except for the last:

1. One program per edge finds how far that edge can be postponed, using binary searches in the sorted CSR rows. No $n \times n$ table is needed.
2. No edge of the current block may support the domination of another. Its earliest possible time still counts as a neighbour arrival.
3. Each decision therefore stays valid after any subset of the others, so applying the block at once equals applying its edges one after another.
4. Each edge tries at most eight supporting neighbours. Stopping early only leaves collapses unused.
5. Consecutive ranks can hold a whole clique, for example with tied distances, and then no edge finds support outside its block. If more than half of the edges survive, a second pass forms blocks by lower endpoint instead.

The diagrams are exact, but the collapsed graph can keep more edges than
the serial result. Graphs with at most 512 edges form a single block and
are not collapsed. Graphs with a vertex degree above 2,048 skip the kernel
and use giotto-ph's own collapse.

The surviving edges form a COO matrix for `gph.ripser_parallel`, without isolated
vertices. It runs on one thread. With giotto-ph 0.2.4 we saw runs on 8 or more
threads occasionally lose intervals on a sparse 50,000-point input.

## 3b. Čech H0 and H1

`cech_persistence` uses the squared diameter of the minimum enclosing ball as
filtration value $v$. It keeps only edges and triangles that can matter.

1. **Critical edges.** If a point $m$ lies inside the ball of $pq$, triangle
   $pqm$ enters together with $pq$, so $pq$ is replaced by the path $pm + mq$
   of shorter edges. The remaining edges form the Gabriel graph, which contains
   the minimum spanning forest (Bjerkevik, Giunti, Schenfisch and Scolamiero, 2026).
2. **Obtuse triangles.** If $r$ is inside the ball of $pq$, the replacement above
   turns the boundary of $pqr$ into those of $prm$ and $qrm$, which have smaller values.
3. **Redundant triangles.** If $v(pqc)$, $v(prc)$ and $v(qrc)$ are all below
   $v(pqr)$ for some point $c$, the three boundaries add up to that of $pqr$.
   Strict inequality makes the removals well founded, in any order. Every point
   inside the ball of an acute triangle is such a $c$.
4. **Edges without triangles.** Let $o$ be the middle of $pq$ and $\ell = |pq|$. An
   acute triangle with longest edge $pq$ has $\ell^2 < v \le \frac43 \ell^2$. The centre
   of its ball is $o + h$ with $h \perp pq$ and $4|h|^2 = v - \ell^2$. For a point $s$
   inside the ball of $pq$, let $\delta = \frac14 \ell^2 - |s - o|^2$, and let $z$ be the
   part of $s - o$ orthogonal to $pq$. The ball of the triangle contains $s$ if
   $\delta + 2 h \cdot z > 0$, so certainly if $\delta^2 > (v - \ell^2)\,|z|^2$. By rule
   3 the triangle is redundant then. With the largest $v$ that is possible, $\frac43
   \ell^2$ or the cutoff, one point $s$ shows this for all triangles with longest edge
   $pq$.

A right triangle counts like an obtuse one here. The triangle that rule 1 pairs with $pq$
comes first among those of the same value. Keeping a redundant simplex never changes the
diagram, it only costs time.

### Search in a graph

All pairs with $v$ below a limit $T$ become the edges of a graph, with the tiles, sorted
neighbour lists and lookup tables of Rips (Stages 1 and 3) but with squared lengths in
float64 (`cech_graph.py`). For an edge $pq$, the points that rules 1 to 4 look at are at
most $\ell$ away from $p$ and $q$. They are common neighbours of $p$ and $q$ by earlier
edges. Rule 3 also holds for some points further away, which are not tried.

1. **Near neighbours.** One program per point $p$ takes 32 of its edges $pq$ at a time
   and tests the 32 nearest neighbours $s$ of $p$ from coordinates. With
   $x = (s - p) \cdot (q - p)$, rule 4 needs only $x$, $|s - p|^2$ and $\ell^2$. This
   settles most edges in low dimension: 85% for 100,000 uniform points in space.
2. **Common neighbours.** Every other edge gets a program whose lanes hold the list of
   one end. The point closest to $o$ replaces the edge by rule 1. Rule 4 is applied to
   each triangle with its own $v$. The three points closest to $o$ are tried as $c$ in
   rule 3 for all triangles at once. Then every triangle $pqr$ that is left takes one
   step: the distances from $r$ to all lanes show whether any of them is such a $c$.
3. **Small matrix.** As in Rips H1, edges in the boundaries of the needed triangles are
   replaced until only births and forest edges are left, and the same code pairs them.

For 29,339 conformations of a ring of 11 atoms with 2.5 million edges, 1.1 million of
47 million triangles remain, and H0 and H1 take 0.08 s on an A40. The search needs about
140 bytes per edge.

**Stopping early.** The rule of Rips H1 holds with critical edges in place of open ones:
if no class is left at $T$, and every later critical edge joins two components, the H1
diagram is complete. Every other later edge enters together with an obtuse triangle that
replaces it by earlier ones, so no class starts, and none is left to end.

The first graph has about 24 edges per point. For the pairs after it, 32 near neighbours
of either end and 32 random points usually include one inside the ball. Balls around
blocks of 32 points decide this for many pairs at once. Exact scans, the longest pairs
first, then find the last critical edges, and $T$ is set a little behind them.

**Outliers.** A few points far away often start and end a class very late. A graph up to
there would have nearly all pairs. But a triangle with $v \ge T$ has $\ell^2 \ge \frac34 T$,
and near neighbours settle most of such pairs by rule 4. If few are left, the
triangles on them are searched among all points (`cech_late.py`). A program per pair
applies the same rules and only reads blocks of 128 points whose balls meet the region
in question. The boundaries of these triangles are brought down to edges of the graph
and later critical edges, and all triangles are paired again. For 100,000 normally
distributed points in space without a cutoff, the graph has 0.3% of all pairs, and the
whole computation takes 0.3 s. If too many pairs are left, a larger graph follows. As
for Rips, a sample of 512 points then tells how long a class may live.

**Rounding.** Let $u = 2^{-24}$. The tests in lists use float32 squares, each rounded once,
and divide by $\ell^2$. This gives $\delta / \ell^2$ and $|z|^2 / \ell^2$ within $9u$,
and rule 4 allows for $10^{-6}$ in both. With $d$ coordinates, sums of rounded
squares have a relative error of at most $(d + 3)\,u$ each, and the tests allow for
$\eta = (8d + 32)\,u$. For whole blocks of points $q$, rule 4 is a condition on the
angle between $s - p$ and $q - p$, whose sine may be off by $\sqrt\eta$ if it is
small. Coordinates above $2^{55}$ times the cutoff could overflow, and squares below
$2^{-80}$ of its square lose digits. The search beyond the graph leaves both to larger
graphs. Ball values, comparisons between simplices, and inner points that
float32 cannot decide use float64 squares of the original coordinates, as in Rips. A
point counts as inside a ball if it is so by a relative margin of $10^{-10}$. Edges whose
squares differ by a factor of $2^{90}$ or more are searched with separate scales.

### Other searches

Two older searches apply the same rules without a graph. They take over if it would
have more than $2^{25}$ edges and too many pairs beyond it are left open, or if an edge
has more than 16,384 closer neighbours at both ends.

Up to 2,000 points with a radius or 5,000 without, dense matrices hold all squared
distances (`cech.py`). Triton kernels test all pairs, all third points and all $c$. The
pair scan is $O(n^3)$ in the worst case, and the matrices take $O(n^2)$ memory. If edges
below the cutoff differ in length by more than about $10^{24}$, the matrix is rescaled
for the short ones, so that their squares do not underflow.

Larger clouds are searched from coordinates (`cech_stream.py`):

1. **Order.** Median splits along principal directions put nearby points into
   blocks of 64, each with an enclosing ball. Every point also gets a table of its
   256 nearest points, itself included, up to rounding, and a radius within which
   that table is surely complete.
2. **Pairs.** Only block pairs within reach of `max_radius` are enumerated. Pairs that
   rule 4 settles with one of the 32 nearest neighbours of $p$ are never stored.
3. **Scans.** Inner points of $pq$ and third vertices of triangles with longest edge
   $pq$ lie within $\frac{\sqrt 3}{2}|pq|$ of its midpoint. The scan reads the
   neighbour table if it is complete up to $|pq|$, otherwise the blocks that meet
   this ball. Long pairs first try 2,048 random points, which settle most of them.
   The table can miss a point $c$ of rule 3, which only keeps a redundant triangle.
4. **Gradient.** Inner points of the edges on replacement paths are found on demand.
   The choice depends only on the edge.

For triangles the bounds on $v$ are directed: the error of $a + b - c$ is relative to the
longest side and can exceed a very short one.

If more than 10% of all pairs survive step 2, as in unbounded clouds of high
intrinsic dimension, clouds of up to 16,000 points use the matrix instead. So do
clouds whose shortest lengths or radius are below about $10^{-24}$ of the extent. Larger
ones raise an error in that case.

All searches first merge repeated points, which only add zero H0 bars. Squared
lengths are float64 sums, so values that agree within their rounding error count as
tied, also at the cutoff.

## 4. Complexity Analysis

### Per-Stage Costs

| Stage | CPU (ripser) | flash-ph | Improvement |
|-------|-------------|----------|-------------|
| Edge enumeration | $O(n^2 d)$ | $O(n^2 d / B^2)$ for boxes, $O(B^2 d)$ per remaining tile | Far tiles are skipped, pairs that pass are computed again in float64 |
| Neighbour lists | — | one float32 sort of $E$ lengths, then one sort per list | No global sort of $2E$ entries for degrees up to 4,096 |
| H0 forest | $O(E \log E)$ serial | $O(\log n)$ edge-selection rounds plus contraction passes | Parallel component minima |
| Links (H1) | implicit | per edge, $O(\bar{d})$ lookups or $O(n / 32)$ words per step. Up to four coordinates: $O(\bar{d})$ float32 tests, 32 edges at once | No list of triangles |
| Edge collapse (H1 + H2) | — | one Triton program per edge, about 64 blocks | GPU parallel |
| Reduction | $O(E_{res} \cdot \bar{c})$ | births and critical triangles only (H1), giotto-ph on the collapsed graph (H1 + H2) | Fewer and shorter columns |

Where:
- $B$ = block size for edge enumeration (32)
- $\bar{d}$ = average vertex degree
- $\bar{c}$ = average column density in reduction
- $E_{res} \approx 0.02 E$ = residual (non-apparent) edges

### Where flash-ph Wins and Loses

**Wins** (sparse regime, density < 30%):
- The GPU evaluates many distance tiles concurrently and emits only qualifying edges.
- The link of every edge is searched independently, and few triangles are critical
- Boruvka MST has $O(E)$ parallelism per round
- Parallel edge collapse leaves giotto-ph a much smaller graph when many edges are dominated

**Loses** (H1 + H2 in the dense regime, density > 40%, or on high-dimensional random data where few edges collapse):
- Column reduction becomes the bottleneck: $O(E_{res} \cdot \bar{c})$
- $\bar{c}$ grows with density (longer XOR chains)
- giotto-ph reduces these columns on one CPU thread
- GPU preprocessing overhead (kernel launches, data transfers) adds latency with little benefit

H1 requests never list the triangles (Stage 3), and on dense graphs they stop early, so density matters much less.

**Crossover** for H1 + H2: at ~30% edge density, the GPU preprocessing advantage is fully consumed by the column reduction cost. Above this, CPU methods with optimized BLAS win.

## 5. Correctness Guarantees

### Diagram comparisons with Ripser

The persistence benchmark checks each timed cloud against Ripser, outside
the timing window. For each dimension it compares positive-length finite
intervals and the births of infinite intervals separately. Both groups must
match one-to-one, including multiplicity, with an absolute endpoint tolerance
of `1e-4`. Exactly zero-length bars are excluded from this comparison. They
remain available in simplex pair queries.

This tolerance applies to interval endpoints only. An edge at the cutoff
can change the graph and its Betti numbers. For tests involving exact
threshold ties, give the reference the same strictly filtered graph.

### Threshold and Essential Bars

When computing with a finite threshold $\varepsilon$, features born below $\varepsilon$ whose death time is at or above $\varepsilon$ appear as **essential bars** (death = $\infty$). These represent:
- H0: connected components that persist beyond $\varepsilon$ (always exactly 1 for a connected point cloud)
- H1: loops that are never filled by triangles within the threshold
- H2: voids that are never filled by tetrahedra within the threshold

For the Clifford torus $T^2 \subset \mathbb{R}^4$ with $n=500$:
- H1 features die at filtration ~1.23
- H2 feature dies at filtration ~1.28
- At threshold 1.1: H1 essential bars = 2, H2 essential bars = 1 → correct Betti numbers $(\beta_0, \beta_1, \beta_2) = (1, 2, 1)$

**Caveat**: The threshold at which essential bars stabilize to true Betti numbers is sample-dependent — it must exceed the birth time of the last significant feature, which varies with $n$ and the random seed.

## 6. Memory Model

### GPU Memory

Each launch over tiles or boxes handles at most $2^{20}$ of them, which need 200
bytes each, **200 MiB** in all. Afterwards only tiles with a marked pair are kept.
This bound excludes framework scratch space, inputs, outputs and downstream
allocations. Pairs of boxes need another 8 bytes per $2^{20}$ pairs of points, which
is 0.4 GB for 10 million points.

The edge list and CSR adjacency require $O(n+E)$ storage. The neighbour lists
of automatic H1 diagrams and the search of the links take about 100 bytes per edge,
and the table of tiles 4 bytes per $32^2$ pairs of points, up to 1 GiB. On
dense graphs of up to 32,768 points, a matrix of $n^2$ float32 lengths is used if it
takes at most a quarter of the free memory, and then only the edges of the prefix
count. The prefix is not bounded: if all lengths are equal, it is the whole graph.
The bit rows of Stage 3 need a matrix of $n^2$ int32 edge ranks and about 1 GiB. CPU simplex pairs store four int32 arrays of
length $T$ and a cofacet table with $3T$ entries. Explicit CUDA reduction
has additional costs for sparse supports, simplex keys and requested outputs.

### CPU Memory

The giotto-ph handoff stores $O(n+E)$ COO entries, including the diagonal.
Automatic H1 diagrams only hold what the GPU leaves of the matrix of births and
critical triangles, and its reduced rows. CPU simplex pairs store their residual columns in a
pool and raise `MemoryError` if it exceeds its capacity.

### CUDA reduction tradeoffs

Automatic H1 + H2 diagrams collapse edges on CUDA and reduce on the CPU.
Automatic H1 diagrams reduce a much smaller matrix there (Stage 3).
Explicit GPU diagrams and simplex queries use parallel sparse column
operations. Their cost depends on the number of unresolved pivots, the
length of dependent chains, and the size of intermediate supports.
A small residual problem may be dominated by kernel launches.

### Historical scaling results (A100-80GB, automatic H0+H1 diagrams)

These timings and memory measurements predate the bounded edge slabs,
full forest contraction and explicit sparse CUDA reduction. They describe
the earlier automatic diagram pipeline. Measure the current implementation
on the target GPU before using these figures for capacity planning.

flash-ph targets $d \geq 4$ where Alpha complexes are unavailable. The practical ceiling depends critically on **graph density**, which in turn depends on the interplay between the data geometry and the threshold.

#### High-Dimensional Data (Sparse Regime)

In $d \geq 10$, distance concentration keeps the Rips graph naturally sparse at moderate thresholds. This is flash-ph's sweet spot:

| n | d | threshold | edges | time | GPU mem |
|---|---|-----------|-------|------|---------|
| 10,000 | 10 | 1.60 | 26K | 19ms | 19MB |
| 100,000 | 10 | 1.10 | 81K | 114ms | 266MB |
| 500,000 | 10 | 0.90 | 298K | 2.0s | 6.5GB |
| 50,000 | 50 | 6.20 | 31K | 134ms | 75MB |
| 200,000 | 50 | 6.00 | 176K | 1.7s | 1.1GB |

$d = 4$ with sparse thresholds (local structure, not full manifold topology):

| n | threshold | edges | time | GPU mem |
|---|-----------|-------|------|---------|
| 50,000 | 0.35 | 566K | 942ms | 857MB |
| 200,000 | 0.23 | 1.7M | 3.3s | 2.0GB |
| 1,000,000 | 0.11 | 2.3M | 4.9s | 26GB |

#### Low-Dimensional Manifolds (Dense Regime)

For data sampled from a low-dimensional manifold (e.g., the Clifford torus $T^2 \subset \mathbb{R}^4$, a 2D manifold in 4D ambient space), topology-preserving thresholds produce **dense** Rips graphs. This is a fundamental limitation of the Rips complex, not specific to flash-ph.

On the Clifford torus with threshold $\varepsilon = 1.10$ (needed for correct $\beta_1 = 2$ via essential bars):

| n | edges | density | triangles | topology correct? |
|---|-------|---------|-----------|-------------------|
| 500 | 29K | 23% | ~1.5M | Yes ($H_1$ ess = 2) |
| 1,000 | 117K | 23% | ~12M | Yes ($H_1$ ess = 2) |
| 2,000 | ~470K | 23% | ~42M | Triangle limit exceeded |

**Why**: the torus is a 2D manifold, so for a fixed threshold the number of neighbors per point is $O(n \cdot \varepsilon^2 / \text{area})$ — density stays at ~23% regardless of $n$. Edge count grows as $O(n^2)$ and triangle count as $O(n^3)$. All Rips-based methods (ripser, giotto-ph, flash-ph) hit this wall.

**Practical limits by data type:**

| Data type | Max n (correct topology) | Max n (sparse threshold) | Recommended alternative |
|-----------|------------------------|-------------------------|------------------------|
| Random $d \geq 10$ | ~500K | ~500K (same) | — |
| Random $d = 4$ | ~1K (topology-preserving) | ~1M (local features) | — |
| 2D manifold in $\mathbb{R}^4$ | **~1K** | ~1M (no topology) | Flood complex, Alpha ($d \leq 3$) |
| 1D manifold (circle) | ~500 (topology-preserving) | ~1M (local) | Alpha complex |

For large-scale manifold data where global topology matters, use the **Flood complex** (available in flash-tda as `flood_persistence`) which avoids the dense Rips problem by flooding a Delaunay triangulation of landmarks.

#### Hard Constraints

1. **H2 vertex limit**: $n < 65{,}536$ (16-bit packing in int64 keys). Does not apply to H0/H1.
2. Automatic H1 diagrams on CUDA allow $2^{31}-1$ critical triangles, but there is no limit for others. Each edge needs an end with at most 16,384 earlier neighbours, unless bit rows settle its link (Stage 3). Otherwise H1 falls back to giotto-ph. CPU simplex-pair queries raise `OverflowError` above $(2^{31}-1)/3$ triangles and `MemoryError` if stored columns exceed 100 million entries. The CUDA link scanner and giotto-ph follow separate paths.
3. CSR adjacency uses signed int32 offsets and requires $2E \leq 2^{31}-1$. For automatic H1, up to $2^{24}$ pairs near the cutoff count as well. Available memory can impose a tighter limit.

## 7. Historical roofline analysis (A100-80GB, automatic backend)

The A100-80GB has peak FP32 throughput of 19.5 TFLOPS and memory bandwidth of 2.0 TB/s, giving a **ridge point of 9.75 FLOP/byte**. Operations below this arithmetic intensity (AI) are memory-bound; above it, compute-bound.

### Per-Stage Characterization

| Stage | Arithmetic Intensity | Bound | Why |
|-------|---------------------|-------|-----|
| **Edge enumeration** | $\sim n \cdot d / 2$ FLOP/B (260–21,000) | **Compute** | Pairwise distance is pure arithmetic; output is sparse (few bytes written per n² comparisons). At n=100K d=10: 1.2 TFLOP/s attained (6% of peak). |
| **Boruvka MST** | ~0.2 FLOP/B | **Memory** | Dominated by scattered reads/writes to union-find arrays. Each round scans all edges but does minimal arithmetic per edge. |
| **Triangle enumeration** | ~0.3–0.8 FLOP/B | **Memory** | CSR merge-intersection is pointer-chasing: load two sorted adjacency lists, advance pointers based on comparisons. Irregular access patterns prevent coalescing. |
| **Apparent pair detection** | ~1–2 FLOP/B | **Memory** | `scatter_reduce(min)` + `searchsorted` over cofacet CSR. Reduction is memory-bound; searchsorted has good locality but low arithmetic. |
| **Numba residual** | ~0.1 FLOP/B | **Memory (CPU)** | Serial XOR chain-chasing on CPU. Completely latency-bound — each step depends on the previous pivot. |
| **giotto-ph C++ reduction** | ~0.5 FLOP/B | **Memory (CPU)** | Lockfree parallel column reduction. Better than Numba but still memory-bound due to sparse column access patterns. |

### Roofline Diagram (Conceptual)

```
                    A100-80GB Roofline
  GFLOP/s
  19,500 |..................................................... peak FP32
         |                                              .
         |                                         .
   1,165 |  - - - - - - - - - - - - - - - - - ★ edge enum (n=100K d=10)
         |                                .
         |                           .
         |                      .     ridge: 9.75 FLOP/byte
         |                 .
         |            .
      52 |  - - ★ edge enum (n=10K d=10)
         |       .
      15 |  ★ edge enum (n=10K d=4)
         |  .
         | .
         |.
   2,000 |★ mem BW ceiling (2 TB/s)
         |
         | ★ Boruvka (0.2)       AI (FLOP/byte) →
         | ★ Triangle enum (0.3-0.8)
         | ★ Apparent pairs (1-2)
         |___________________________________________________
         0.1    1      10     100    1000   10000   100000
```

### Key Observations

1. **Edge enumeration is compute-bound** and scales well with n and d. At n=100K d=10, it attains 1.2 TFLOP/s — respectable but only 6% of A100 peak. The gap is due to the threshold comparison + compaction (irregular output writes) preventing full utilization. Higher d increases AI linearly (more FLOPs per distance computation).

2. **All other GPU stages are memory-bound.** Boruvka, triangle enumeration, and apparent pair detection are dominated by irregular memory access patterns (pointer chasing in CSR, scattered union-find updates, sparse scatter_reduce). These operations are fundamentally hard to compute-optimize on GPUs.

3. **The CPU stages are latency-bound.** Numba residual reduction and giotto-ph C++ reduction chase pivot chains where each step depends on the previous result. No amount of memory bandwidth helps — it's serial data dependency.

4. **The pipeline is balanced by design.** The compute-bound stage (edge enumeration) runs first and outputs a sparse representation. The memory-bound stages (Boruvka, triangles, apparent pairs) operate on this sparse output, keeping total data movement proportional to E, not n². The CPU stages handle only ~2% of columns.

### Optimization Opportunities

| Stage | Current bottleneck | Potential improvement |
|-------|--------------------|----------------------|
| Boruvka | Scattered union-find updates | Path-halving, root compression in shared memory |
| Triangle enum | Pointer chasing in CSR | Blocked CSR with shared-memory merge |
| Apparent pairs | scatter_reduce atomics | Warp-level reduction, deterministic merge |
| Residual reduction | Serial pivot chains (CPU) | **SpecSeq++ GPU parallel reduction** |

Use `python -m flash_ph.bench.bench_gpu_pairs` to measure end-to-end CUDA query time and peak additional PyTorch allocation on the target GPU.

## 8. Numerical Considerations

### Precision

flash-ph converts input coordinates to `float32`. Edge enumeration and
the threshold helpers use direct coordinate differences to avoid losing
small distances through cancellation at large offsets. Coordinates that
round to the same float32 value during conversion remain indistinguishable.

- Squared differences are summed in float64. Products and sums are rounded
  separately and follow the order of the coordinates, on the CPU and on CUDA. The
  length is compared with the cutoff in float64, then rounded once to float32. That
  value orders the edges, goes to every reducer and is the reported endpoint.
- Rounding is monotone, so the diagram is that of the float64 lengths with
  rounded endpoints. Bars whose endpoints then agree have zero length.
- Equal lengths stay equal if all partial sums of squares are exact in float64,
  for example integers below $2^{53}$. Other sums carry a relative error of about
  $d \cdot 2^{-53}$ and depend on the order of the coordinates, which can matter
  for exact ties and at the cutoff.
- Edges of equal length are ordered by their colex index. Automatic H1 uses the
  order of the tiles instead, which does not change the diagram.

**Lengths from float32 arithmetic.** On many GPUs float64 is 32 to 64 times slower
than float32. That does not matter for the few pairs of a sparse graph. The matrix of
all lengths uses float32 pairs instead and proves each result.

With $u = 2^{-24}$ and the exact sum $S$ of the squares $W$:

1. A difference $a - b = s + e$ is exact as two numbers. $p = \mathrm{fl}(s^2)$ and
   $q = \mathrm{fl}(2se + \mathrm{fl}(s^2 - p))$, each with a fused operation, give
   $|p + q - W| \le 6u^2 W$ up to underflow.
2. Four such squares are added to a new pair. Each step keeps the error of the
   leading sum exactly. The result is then added to the total, and the two parts are
   normalized. The error is at most $(81 + 5 \lceil d/4 \rceil)\, u^2 S$.
3. One Newton step on the rounded root gives $r + \delta$. Together with the error of
   the float64 reference, at most $(d + 6)\, 2^{-53} \sqrt S$, the reference lies
   within $\tau r$ of it for
   $\tau = (129 + 5 \lceil d/4 \rceil + d/16)\, u^2$. This bound holds for
   $d \le 10{,}000$ and includes the rounding of $\tau r$ and $\delta \pm \tau r$.
4. Rounding is monotone. If $r + (\delta - \tau r)$ and $r + (\delta + \tau r)$ round
   to the same float32 number, so does the reference.

Pairs that fail this test, lie at the cutoff, or have a sum outside
$[2^{-60}, 2^{120}]$ are computed in float64. That is fewer than one in a thousand for
random points in 4,096 dimensions. The proof needs every rounding as written, so these
kernels are compiled without automatic fused operations.

**Links from float32 coordinates.** Let $\ell = |ab|$, scaled so that no edge is
longer than 1, and let $x$ and $y$ be at most $\ell$ away from $a$. Then

$$\tfrac12 \left(\ell^2 - |x - y|^2\right) =
(x - a) \cdot (y - a) - \tfrac12 |x - a|^2 - \tfrac12 |y - a|^2 + \tfrac12 \ell^2 .$$

Every difference of coordinates has a relative error of at most $u$, so nothing is lost
for points far from the origin. The computed right side is off by at most
$(2.5 d + 9)\, u \ell^2$ to first order. A comparison counts as certain if it exceeds
$(4 d + 32)\, u \ell^2$. Then $|x - y|$ and $\ell$ differ by more than
$(1.5 d + 23)\, u \ell$, and their float32 lengths, each off by at most a factor
$1 \pm u$, are ordered in the same way. Ties are never certain. Edges with
$\ell < 2^{-39}$, whose squares might underflow, go to the search in lists. So do
edges whose stored length is below $2^{-125}$, because float32 numbers below $2^{-126}$
have fewer digits.

### Simplex ordering and matrix export

The native queries order edges by length, then colex. Higher simplices of the same dimension
are ordered by maximum edge rank, then colex. For each last edge uv,
earlier common neighbours w in increasing order generate all triangles
uvw. For x < w adjacent to u, v and w via earlier edges, the tetrahedron
uvxw has latest facet uvw. The first such x gives its apparent partner.

### Pruning and CUDA column operations

Let S be the latest facet, either uv or uvw. The link scan visits valid
extra vertices in increasing order. Its first match a gives an apparent
pair with S. For a later match x, suppose ax is an edge earlier than uv.
Then S together with a and x is a simplex. Over F2, its boundary has zero
boundary. The column for S plus x therefore equals the sum of the other
facet columns. All those columns precede it. Removing u or v lowers the
last edge, removing x gives the first match, and removing w (if present)
lowers colex because a < x < w. Discarding such a column preserves every
prefix span, including at ties.

For H2 the earlier common neighbours of uv form an ordered link. Up to
the first vertex missing an earlier edge to the smallest vertex, every
tetrahedron beyond each apparent match satisfies the rule above. The
first vertex missing that edge must itself be processed. A triangle
with an apparent tetrahedron is an H2 birth and cannot kill H1.
When all nonempty links have this smallest vertex adjacent to every
other link vertex, H1 deaths are exactly the first triangles and every
H2 birth is apparent. Interval queries then need only the edge graph.

### Component pruning for H2

Fix the last triangle uvw of a tetrahedron and let e be the rank of uv.
Take the earlier common neighbours of u and v, restrict to x < w with
rank(wx) < e, and join x to y exactly when rank(xy) < e. Keep the
smallest x in each connected component. This is the representative rule
for a [reduced Rips filtration](https://arxiv.org/abs/2412.07805) with
the package's ordering of ties.

To see why the simplex identities survive, take adjacent x and y.
The boundaries of uvwx and uvwy differ by a sum of earlier columns,
using the boundary of the boundary of uvwxy over F2. Dropping u or v
decreases the last edge rank. Dropping w gives uvxy, earlier because
both x and y precede w. Along a path the intermediate columns cancel,
even if some path vertices follow the endpoint being discarded.
The component minimum therefore spans the same prefix together with
earlier columns. Each omitted column would have reduced to zero.
All triangle rows stay available for later boundaries.

CPU H2 pairs traverse these components as sets. CUDA packs each
edge link into 32-bit adjacency words for widths up to 1,024.
One bitmap describes adjacency and another records representatives
other than the implicit first partner. They use at most 8 MiB each
plus at most 1,023 preceding adjacency rows when a tile cuts a link.
These figures exclude the triangle table, compacted indices, sparse
supports and output. For wider links only the affected ranges use
the first-witness intersection. Both paths preserve triangle order
across tiles and batches.

### Streaming explicit CUDA H2 diagrams

For each edge, the scan counts its earlier common neighbours and finds
the first one missing an earlier edge to the smallest neighbour. If
there is no such exception, the first triangle kills H1 and every later
triangle pairs with a tetrahedron at the same diameter. This edge
needs no triangle storage even if another edge has an exception.

A 64-bit prefix sum counts triangles in the remaining links. Move each
cut at a multiple of 131,072 back to the start of its link and merge
repeated cuts. Each tile contains complete links and at most 131,072
plus n − 2 triangle keys. The component scan emits residual tetrahedra
and marks non-first triangles with no apparent tetrahedron. Only these
marked triangles still need classification.

The reduction uses (edge rank, w) as a stable triangle row and
(edge rank, w, x) as a tetrahedron key. Each vertex uses 16 bits.
The two directed CSR entries per edge fit in signed 32-bit offsets,
leaving at most 30 bits for the rank. A local column index uses at most
16 more bits, so a sparse support entry occupies at most 62 bits.
An apparent pivot from an earlier tile can be reconstructed from the
first neighbour before the exception, or by intersecting the three
sorted adjacency lists. A column with unchanged last row can skip this
lookup on the next round since an apparent pivot would have lowered it.

H2 deaths can be computed before H1. Every reduced tetrahedron boundary
is a cycle over F2. If nonzero, its last triangle has boundary equal to
a sum of earlier triangle boundaries, so that triangle must be an H2
birth. Reduce the marked triangles for H1 and remove those that kill H1.
The remaining triangles give H2 births, with infinite death for rows
without a pivot. This removes the need for a global triangle table in
diagram queries. The number of marked triangles, reduced supports and
output intervals can still grow with the input.

### Sparse reduction

Each residual batch stores sorted (column, row) entries. In each round,
columns with a shared last nonzero row add the earliest such column.
Already established pivots take precedence. Their supports come from
earlier batches or the implicit apparent boundary. Every addition comes
from an earlier column and strictly lowers the target pivot. Hence the
rounds terminate, preserving the span of each prefix and the pair order.
Only reduced non-apparent pivots survive between batches. A sorted
index maps each pivot row to the offset and length of its support.
This avoids multiplying two potentially 46-bit row keys and keeps
the supports in insertion order. Sparse fill and scans over candidate
cofacets can still be large.

Matrix export interleaves dimensions by diameter, then dimension.
It retains every column through dimension max_dim + 1 and disables pruning.
Every column addition to R also applies to V, which starts at the identity.
This preserves R = DV over F2. CPU and CUDA may choose different valid
bases and reduced columns with the same pivots. The diagram and pair
paths have no basis matrix.

## 8. Related Work and Landscape

### 8.1 Ripser (Bauer, 2021)

The foundational algorithm that flash-ph builds on. Introduced three key optimizations: cohomology instead of homology (process $E$ columns instead of $T$), apparent pairs (~98% resolved without reduction), and implicit coboundary matrix (never materializes the boundary matrix). All subsequent Rips PH software builds on these ideas.

- Bauer, U. "Ripser: efficient computation of Vietoris-Rips persistence barcodes." *JACT*, 2021.

### 8.2 Ripser++ (Zhang et al., SoCG 2020)

The first GPU-accelerated Rips PH software. Parallelizes apparent pair detection on GPU using a 2-layer hashmap data structure. Achieves **30x over ripser**. Non-apparent columns fall back to CPU "submatrix reduction."

**Key difference from flash-ph**: Ripser++ still constructs the full $O(n^2)$ distance matrix on CPU before GPU processing. flash-ph moves edge enumeration itself to GPU (Triton), producing a pre-thresholded sparse edge list. Ripser++ also uses CUDA C++ (harder to modify/extend), while flash-ph uses Triton/PyTorch. Ripser++ is unmaintained (last commit 2021).

- Zhang, S. et al. "GPU-Accelerated Computation of Vietoris-Rips Persistence Barcodes." *SoCG*, 2020.

### 8.3 giotto-ph (Burella Schiavo et al., 2021)

Lockfree multicore C++ implementation of ripser + GUDHI edge collapse. Establishes the CPU state-of-the-art, surpassing Ripser++ with 5-10 CPU cores. flash-ph uses giotto-ph as its C++ reduction backend for automatic diagrams.

- Burella Perez, J., Hauke, S., Lupo, U., Caorsi, M., and Dassatti, A. "giotto-ph: A Python Library for High-Performance Computation of Persistent Homology of Vietoris-Rips Filtrations." *arXiv:2107.05412*, 2021.

### 8.4 Edge Collapse (Boissonnat & Pritam, SoCG 2020)

Shows that "dominated" edges in a flag complex can be removed using only the 1-skeleton, preserving persistent homology. Reduces edge count by 66-86% as a preprocessing step. Implemented in GUDHI and giotto-ph.

flash-ph runs its own exact parallel version on CUDA (Stage 4). CPU diagrams use giotto-ph's `collapse_edges=True`.

- Boissonnat, J.-D. and Pritam, S. "Edge Collapse and Persistence of Flag Complexes." *SoCG*, 2020.

### 8.5 Reduced Vietoris–Rips Filtration (Koyama et al., 2023)

For each edge, takes the common neighbours joined to both ends by earlier edges (the lune) and keeps one triangle per connected component. Theorem 4.1 shows that degree-1 persistence stays the same, and an appendix treats higher degrees. The authors' CPU implementation is EuclideanPH1.

flash-ph uses this rule in two places. Automatic CUDA H1 diagrams search the components of every link (Stage 3), and explicit H2 queries prune tetrahedra by components. Stage 3 also follows the second paper below in replacing edges along a discrete gradient.

- Koyama, M. A., Mémoli, F., Robins, V., and Turner, K. "Computation of degree-1 persistent homology on larger point-clouds using the Reduced Vietoris-Rips filtration." [arXiv:2307.16333](https://arxiv.org/abs/2307.16333), 2023, revised 2026.
- Koyama, M. A., Robins, V., and Turner, K. "The distilled Vietoris Rips filtration for persistent homology and a new memory efficient algorithm." [arXiv:2412.07805](https://arxiv.org/abs/2412.07805), 2024.

### 8.6 SpecSeq++ (JPDC 2025)

The first fully GPU-parallelized *explicit* boundary matrix reduction. Uses spectral sequence decomposition to partition the boundary matrix into blocks with dynamic load balancing. Reports **62-88x average speedup** (up to 775x peak) over serial reduction.

This is the most promising complement to flash-ph: SpecSeq++ parallelizes the *reduction* stage (the part flash-ph delegates to CPU). Combining flash-ph's GPU sparse complex construction with SpecSeq++-style GPU reduction could eliminate the dense-regime bottleneck entirely.

- Li, Q., Huang, Z., Chen, Y., Hu, D., Dai, Z., Yu, M., and Liu, Z. "SpecSeq++: A high parallel boundary matrix reduction to support real large-scale point clouds." *JPDC*, Vol. 198, 2025.

### 8.7 Sparse Rips Approximations (Sheehy, 2013; Cavanna et al., 2015)

Constructs an $O(n)$-size filtered complex whose persistence diagram $(1+\epsilon)$-approximates the full Rips filtration. Uses greedy permutations and growing/shrinking balls. The constant depends on doubling dimension.

**Relation**: This is an *approximation* with linear complexity, while flash-ph computes *exact* persistence on a thresholded subcomplex. The sparsity structures differ fundamentally — geometric net-based sparsification vs threshold-based pruning.

- Sheehy, D. "Linear-Size Approximations to the Vietoris-Rips Filtration." *DCG*, 2013.
- Cavanna, N., Jahanseir, M., and Sheehy, D. "A Geometric Perspective on Sparse Filtrations." *CCCG*, 2015. arXiv:1506.03797.

### 8.8 Flood Complex (NeurIPS 2025)

Computes PH on millions of points by flooding a Delaunay triangulation of a small landmark subset. GPU-accelerated via PyTorch. Scales to $n > 10^6$ in 3D. flash-tda (the parent project) implements the Flood complex as `flood_persistence`.

- Graf, F., Pellizzoni, P., Uray, M., Huber, S., and Kwitt, R. "The Flood Complex: Large-Scale Persistent Homology on Millions of Points." *NeurIPS*, 2025. arXiv:2509.22432.

### 8.9 Differentiable PH — TopologyLayer, torchph

TopologyLayer and torchph support backpropagation through persistence diagrams. flash-ph accepts tensors with `requires_grad=True` and computes diagrams, simplex pairs, decompositions and threshold estimates with autograd disabled. These outputs provide no gradient path to the input.

- Brüel-Gabrielsson, R. et al. "A Topology Layer for Machine Learning." *AISTATS*, 2020.
- Hofer, C. et al. "torchph: PyTorch extensions for persistent homology."

### 8.10 Summary: Where flash-ph Sits

| Technique | Ripser | Ripser++ | giotto-ph | SpecSeq++ | Sparse Rips | flash-ph |
|-----------|--------|----------|-----------|-----------|-------------|----------|
| Edge enumeration | CPU $O(n^2)$ | CPU $O(n^2)$ | CPU $O(n^2)$ | CPU | CPU $O(n)$ approx | **GPU Triton** |
| H0 (MST) | CPU serial | CPU serial | CPU serial | — | — | **GPU Boruvka** |
| Apparent pairs | CPU serial | **GPU CUDA** | CPU parallel | — | — | **GPU PyTorch** |
| Boundary reduction | CPU serial | CPU serial | CPU lockfree | **GPU parallel** | CPU serial | CUDA sparse or CPU (Numba/giotto) |
| Edge collapse | No | No | **Yes (C++)** | No | N/A | **Yes (GPU Triton)** |
| Exact? | Yes | Yes | Yes | Yes | No (approx) | **Yes** |
| Sparse input? | COO | COO | Dense/COO | Dense | Geometric net | **Thresholded COO/CSR** |
