function d3graphscript(config = {
    // Default values
    width: 800,
    height: 600,
    charge: -250,
    distance: 0,
    directed: false,
    collision: 0.5,
    link_tension: 1,
    sticky: false,
    color_background: '#FFFFFF',
    node_text_inside: false,
    max_ticks: 300,
    label_zoom_threshold: 0.6,
    canvas_edge_threshold: 2000,
    density_grid_size: 40,
    density_blur: 8,
    density_opacity: 0.6,
    show_density: false,
    dark_mode: false,
    highlight_full_network: true,
    }) {
    
    //Constants for the SVG
    //var width = config.width;
    //var height = config.height;

    // Constants for the SVG
    var width = config.width;
    var height = config.height;
    // When height is null, fill the remaining viewport below the header.
    if (height === null) {
        var header = document.querySelector(".header-row");
        var headerHeight = header ? header.offsetHeight : 0;
        height = window.innerHeight - headerHeight;
    }

    var color_background = config.color_background || '#FFFFFF';
    var sticky = config.sticky || false;
    // Cap how many simulation ticks run before auto-stopping, instead of
    // letting a large graph's force layout cool down naturally over
    // thousands of ticks (each one re-running collision detection over
    // every node). Restarting the simulation (drag, slider changes) resets
    // this counter so it still settles again after each change.
    var maxTicks = (config.max_ticks !== undefined && config.max_ticks !== null) ? config.max_ticks : 300;
    var tickCount = 0;
    // Below this zoom scale, labels are unreadable anyway — hide them (via a
    // single CSS class, not per-element work) instead of rendering thousands
    // of illegible <text> nodes. They reappear once zoomed back in past it.
    var labelZoomThreshold = (config.label_zoom_threshold !== undefined && config.label_zoom_threshold !== null) ? config.label_zoom_threshold : 0.6;
    // Above this many visible edges, draw links on a <canvas> instead of as
    // SVG <line> elements. SVG per-element overhead (DOM node creation,
    // layout, GC) is what makes tens of thousands of edges freeze the page;
    // canvas just issues draw calls into a single bitmap each frame, so cost
    // stays flat regardless of edge count. Nodes stay SVG either way (far
    // fewer of them, and it keeps drag/click/tooltip interactivity simple).
    var canvasEdgeThreshold = (config.canvas_edge_threshold !== undefined && config.canvas_edge_threshold !== null) ? config.canvas_edge_threshold : 2000;
    var useCanvasEdges = false;
    var canvasEl, ctx;
    var currentTransform = { scale: 1, translate: [0, 0] };
    var zoomBehavior = null; // set when SVG is created; used by _jumpToNode to sync state
    // Master on/off switch for edges (independent of the weight/component
    // sliders) — lets the user clear visual clutter on large graphs to see
    // node structure/clustering without redrawing or refiltering anything.
    var edgesVisible = true;

    // ---- VISUAL SCALE MULTIPLIERS (physics panel sliders) ----
    // Independent of the per-node data values; multiplied in at render time so
    // changing them never mutates the underlying data and is instantly reversible.
    var edgeWidthMult = 1.0;   // 0.1 – 5.0, driven by the "Edge Width" slider
    var nodeSizeMult  = 1.0;   // 0.1 – 5.0, driven by the "Node Size" slider

    // ---- PERFORMANCE: cached quadtree for collision detection ----
    // Rebuilding a quadtree from scratch every single tick is O(N log N) and
    // dominates frame time on graphs with thousands of nodes.  We reuse one
    // quadtree across the whole tick instead — the quadtree is still built once
    // per tick (nodes moved since last tick), but NOT once per node per tick.
    var _collideQuadtree = null;
    var _collideTickId   = -1;   // matches tickCount so we rebuild once per tick

    // ---- STATS PANEL (recolor nodes by a network statistic) ----
    // node_pagerank / node_hits_hub / node_hits_authority are precomputed
    // server-side (networkx) and normalized to [0, 1]; the panel just picks
    // which one (if any) drives node fill color. null = original node colors.
    // 'network_clustering' is the one exception: instead of a precomputed
    // per-node number, it's derived client-side (connected components over
    // whatever edges are currently visible past the weight-threshold slider)
    // so it always reflects the network's live, filtered state rather than
    // a static server-side clustering. networkClusters maps node index ->
    // small integer cluster id, recomputed on every applyStatStyling() call
    // while that mode is active.
    var currentStatKey = null;
    var networkClusters = {};
    
    // ---- LAYOUT MENU ----
    // 'force' (default) is the existing physics simulation, unchanged.
    // 'circular' / 'grid' are static, one-shot arrangements: force is
    // stopped, positions are computed directly, and updatePositions() draws
    // them once (no tick loop is running to do it automatically).
    var currentLayout = 'force';

    // COLOR SCHEME
    var statColorScale = d3.scale.linear()
    .domain([0, 0.5, 1])
    .range(["#2166ac", "#f7f7f7", "#b2182b"]);

    // Significance gets its own coloring instead of the continuous
    // statColorScale above: a smooth gradient makes it hard to tell at a
    // glance whether a node actually cleared the significance bar, so this
    // renders as two separate scales that meet at alpha with a visible
    // color jump — reddish below alpha (more significant = redder, i.e.
    // closer to p=0), blueish at/above it (less significant = bluer).
    var SIGNIFICANCE_ALPHA = {{ SIGNIFICANCE_ALPHA }};
    var significanceColorScaleBelow = d3.scale.linear()
      .domain([0, SIGNIFICANCE_ALPHA])
      .range(["#b2182b", "#fddbc7"]);
    var significanceColorScaleAbove = d3.scale.linear()
      .domain([SIGNIFICANCE_ALPHA, 1])
      .range(["#d1e5f0", "#2166ac"]);
    function significanceColor(proba) {
      return (proba < SIGNIFICANCE_ALPHA) ? significanceColorScaleBelow(proba) : significanceColorScaleAbove(proba);
    }
    // Extra cue on top of color: nodes past the alpha threshold also get a
    // bright yellow border, since fill color alone can be subtle to spot
    // across many small nodes.
    var SIGNIFICANCE_BORDER_COLOR = '#ffe600';

    // Categorical palette for network-clustering mode — one color per
    // connected-component id, cycling every 20 clusters.
    var clusterColorScale = d3.scale.category20();
    
    // While a stat is active, nodes/edges get a visibility boost (bigger nodes,
    // thicker/more opaque edges) so the highlighted structure reads clearly.
    var statHighlightActive = false;
    var EDGE_HIGHLIGHT_WIDTH_MULT = 1.8;
    var EDGE_HIGHLIGHT_OPACITY_MULT = 1.6;

    // ---- CLICK-TO-HIGHLIGHT-NEIGHBORS ----
    // Clicking a node dims everything except it and its directly-connected
    // neighbors/edges, and gives those edges a "glow" so the connected
    // structure pops. highlightedNodeIndex is null when nothing is
    // highlighted, or the .index of the currently-highlighted node.
    var highlightedNodeIndex = null;

    // ---- SEARCH ----
    var searchHighlightedIndex = null; // node .index of the current search hit
    // True (default): clicking a node highlights every node/edge in its whole
    // connected component, however many hops away. False: only its directly-
    // connected (one-hop) neighbors/edges light up, the old behavior.
    var highlightFullNetwork = (config.highlight_full_network !== undefined && config.highlight_full_network !== null) ? !!config.highlight_full_network : true;
    // Set (object keyed by node index) of every node reachable from
    // highlightedNodeIndex, recomputed once per click in
    // applyNeighborHighlightStyling() rather than per-frame — used by both
    // the SVG styling pass and drawCanvasEdges() below so the BFS only runs
    // once per highlight change. Null when nothing is highlighted, or when
    // highlightFullNetwork is off (falls back to direct-neighbor checks).
    var highlightedComponentSet = null;
    var NEIGHBOR_DIM_OPACITY = 0.1;
    var EDGE_GLOW_WIDTH_MULT = 2;
    var EDGE_GLOW_COLOR = '#ffcc00';
    var EDGE_GLOW_CANVAS_BLUR = 8; // px, canvas ctx.shadowBlur for the same effect in canvas-edge mode
    // 0–3, driven by the Physics panel "Click Glow" slider. 0 turns the
    // glow off entirely; 1 is the default strength above; higher values
    // amplify width boost and blur. Independent of the neighbor dim, which
    // still applies whenever a node is highlighted.
    var glowStrength = 1.0;
    // Set true by any pan/zoom gesture (see zoom's "zoom" handler below) and
    // read+reset by the background click listener, so dragging the canvas
    // to pan doesn't clear the highlight — only a real click on empty
    // background does. A plain click never fires "zoom" (no translate/scale
    // delta), so this stays false for those.
    var panOrZoomOccurred = false;

    // ---- DENSITY (clustering heatmap) LAYER ----
    // Grid-binned node density, drawn on its own canvas beneath the edges and
    // nodes. Recomputed from live node positions every tick it's visible, so
    // it tracks the force layout as nodes settle/move — cheap since it's a
    // single O(nodes) pass, unlike the edge count this was never the
    // bottleneck. Color scheme adapts to dark mode (updated live via
    // window.d3graphSetDarkMode, called from the dark-mode toggle).
    var densityGridSize = (config.density_grid_size !== undefined && config.density_grid_size !== null) ? config.density_grid_size : 40;
    var densityBlur = (config.density_blur !== undefined && config.density_blur !== null) ? config.density_blur : 8;
    var densityOpacity = (config.density_opacity !== undefined && config.density_opacity !== null) ? config.density_opacity : 0.6;
    var densityVisible = config.show_density || false;
    var darkMode = config.dark_mode || false;
    var densityCanvasEl, densityCtx, densityOffscreen;
    
    // Set the body background color
    document.body.style.backgroundColor = color_background;
    
    //Set up the colour scale
    var color = d3.scale.category20();
    
    var force = d3.layout.force()
      .charge(config.charge)
      .linkDistance((d) => d.edge_distance || config.distance)
      //.linkDistance((d) => config.distance > 0 ? config.distance : d.edge_weight)
      .linkStrength(config.link_tension !== undefined ? config.link_tension : 1)
      .size([width, height]);
    
    // ---- DRAGGING ----
    // Sticky mode: dragstart fixes the node so the simulation stops pulling it.
    //   dragend keeps it pinned (dashed stroke indicator).
    //   Right-click a pinned node to release it back into the simulation.
    // Normal mode: standard free-drag behaviour is preserved.
    
    function dragstarted(d) {
      d3.event.sourceEvent.stopPropagation();
      d3.select(this).classed("dragging", true);
      if (sticky && currentLayout === 'force') {
        d.fixed = true;
        tickCount = 0;
        force.start();
      }
    }
    
    function dragged(d) {
      if (sticky) {
        d.x = d.px = d3.event.x;
        d.y = d.py = d3.event.y;
      } else {
        d3.select(this).attr("cx", d.x = d3.event.x).attr("cy", d.y = d3.event.y);
      }
      // With the force simulation stopped (static layouts), there's no tick
      // to refresh connected edges/labels — update them directly here.
      if (currentLayout !== 'force') updatePositions();
      if (densityVisible) drawDensityLayer();
    }
    
    function dragended(d) {
      d3.select(this).classed("dragging", false);
      if (sticky) {
        // Keep the node fixed and apply a visual "pinned" cue (dashed border)
        d.fixed = true;
        d3.select(this).select(".node-shape")
          .style("stroke-dasharray", "4,2")
          .style("stroke-width", function(d) { return Math.max(parseFloat(d.node_size_edge) || 1, 2); });
      }
    }
    
    var drag = force.drag()
      .origin(function(d) { return d; })
      .on("dragstart", dragstarted)
      .on("drag", dragged)
      .on("dragend", dragended);
    
    // ---- END DRAGGING ----

    // =====================================================================
    // ---- SHAPE RENDERING ------------------------------------------------
    // Supported node_marker values:
    //   'circle'                        – SVG <circle>  (default)
    //   'ellipse'                       – SVG <ellipse> (wider than tall)
    //   'square'                        – square via <path>
    //   'rectangle'                     – wide rectangle via <path>
    //   'triangle' / 'triangle-up'      – upward equilateral triangle
    //   'triangle-down'                 – downward triangle
    //   'diamond'                       – rotated square
    //   'star'                          – 5-pointed star
    //   'hexagon'                       – regular hexagon
    //   'pentagon'                      – regular pentagon
    // =====================================================================

    /**
     * Returns an SVG path `d` string for polygon/star shapes, centred at (0,0).
     * Returns null for 'circle' and 'ellipse' (handled as native SVG elements).
     */
    function shapePathD(marker, r) {
      r = parseFloat(r) || 8;
      var m = (marker || 'circle').toLowerCase();
      switch (m) {

        case 'triangle':
        case 'triangle-up': {
          var h = r * Math.sqrt(3);
          return 'M 0,' + (-r) +
                 ' L ' + (h / 2) + ',' + (r / 2) +
                 ' L ' + (-h / 2) + ',' + (r / 2) + ' Z';
        }

        case 'triangle-down': {
          var h = r * Math.sqrt(3);
          return 'M 0,' + r +
                 ' L ' + (h / 2) + ',' + (-r / 2) +
                 ' L ' + (-h / 2) + ',' + (-r / 2) + ' Z';
        }

        case 'square': {
          var s = r * 1.4;
          return 'M ' + (-s) + ',' + (-s) +
                 ' L ' +   s + ',' + (-s) +
                 ' L ' +   s + ',' +   s  +
                 ' L ' + (-s) + ',' +   s  + ' Z';
        }

        case 'rect':
        case 'rectangle': {
          var w = r * 2.0, h = r * 1.0;
          return 'M ' + (-w) + ',' + (-h) +
                 ' L ' +   w + ',' + (-h) +
                 ' L ' +   w + ',' +   h  +
                 ' L ' + (-w) + ',' +   h  + ' Z';
        }

        case 'diamond': {
          var rx = r * 1.0, ry = r * 1.4;
          return 'M 0,' + (-ry) +
                 ' L '  + rx + ',0' +
                 ' L 0,' + ry +
                 ' L ' + (-rx) + ',0 Z';
        }

        case 'star': {
          var outerR = r * 1.3, innerR = r * 0.5, pts = [];
          for (var i = 0; i < 10; i++) {
            var angle = (Math.PI / 5) * i - Math.PI / 2;
            var rad   = (i % 2 === 0) ? outerR : innerR;
            pts.push(+(rad * Math.cos(angle)).toFixed(3) + ',' + +(rad * Math.sin(angle)).toFixed(3));
          }
          return 'M ' + pts.join(' L ') + ' Z';
        }

        case 'hexagon': {
          var pts = [];
          for (var i = 0; i < 6; i++) {
            var angle = (Math.PI / 3) * i - Math.PI / 6;
            pts.push(+(r * 1.1 * Math.cos(angle)).toFixed(3) + ',' + +(r * 1.1 * Math.sin(angle)).toFixed(3));
          }
          return 'M ' + pts.join(' L ') + ' Z';
        }

        case 'pentagon': {
          var pts = [];
          for (var i = 0; i < 5; i++) {
            var angle = (2 * Math.PI / 5) * i - Math.PI / 2;
            pts.push(+(r * 1.15 * Math.cos(angle)).toFixed(3) + ',' + +(r * 1.15 * Math.sin(angle)).toFixed(3));
          }
          return 'M ' + pts.join(' L ') + ' Z';
        }

        default:
          return null; // circle or ellipse — caller uses native SVG element
      }
    }

    /**
     * Appends the correct SVG shape child to every node <g>.
     * All shapes receive the CSS class "node-shape" for uniform selection.
     *   circle / ellipse  →  native SVG elements positioned via cx/cy in tick
     *   everything else   →  <path> positioned via transform="translate()" in tick
     */
    function appendShape(nodeSelection) {
      nodeSelection.each(function(d) {
        var g      = d3.select(this);
        var marker = (d.node_marker || 'circle').toLowerCase();
        var r      = parseFloat(d.node_size) || 8;
        var shape;

        if (marker === 'ellipse') {
          shape = g.append('ellipse')
            .attr('class', 'node-shape')
            .attr('rx', r * 1.6)
            .attr('ry', r);
        } else if (marker === 'circle' || shapePathD(marker, r) === null) {
          shape = g.append('circle')
            .attr('class', 'node-shape')
            .attr('r', r);
        } else {
          shape = g.append('path')
            .attr('class', 'node-shape')
            .attr('d', shapePathD(marker, r));
        }

        shape
          .style('fill',         d.node_color)
          .style('opacity',      d.node_opacity)
          .style('stroke-width', d.node_size_edge)
          .style('stroke',       d.node_color_edge);
      });
    }

    // ---- END SHAPE RENDERING ----

    // Layered container: canvas (background + edges, used only above
    // canvasEdgeThreshold) sits under a transparent SVG (nodes always render
    // here, for drag/click/tooltip interactivity). The background color lives
    // on the container so it shows through the transparent SVG either way.
    var container = d3.select("body").append("div")
      .attr("id", "graphContainer")
      .style("position", "relative")
      .style("width", width + "px")
      .style("height", height + "px")
      .style("background-color", color_background);

    // Density (clustering heatmap) layer — created first so it stacks
    // beneath both the edge canvas and the SVG node layer.
    densityCanvasEl = container.append("canvas")
      .attr("width", width)
      .attr("height", height)
      .style("position", "absolute")
      .style("top", 0)
      .style("left", 0)
      .style("pointer-events", "none")
      .style("display", densityVisible ? null : "none")
      .node();
    densityCtx = densityCanvasEl.getContext("2d");

    canvasEl = container.append("canvas")
      .attr("width", width)
      .attr("height", height)
      .style("position", "absolute")
      .style("top", 0)
      .style("left", 0)
      .style("pointer-events", "none")
      .node();
    ctx = canvasEl.getContext("2d");

    //Append a SVG to the container. Assign this SVG as an object to svg
    var svg = container.append("svg")
      .attr("width", width)
      .attr("height", height)
      .style("position", "absolute")
      .style("top", 0)
      .style("left", 0)
      .style("background-color", "transparent")
      .call((zoomBehavior = d3.behavior.zoom().on("zoom", function () {
        panOrZoomOccurred = true;
        svg.attr("transform", "translate(" + d3.event.translate + ")" + " scale(" + d3.event.scale + ")");
        svg.classed("labels-hidden", d3.event.scale < labelZoomThreshold);
        currentTransform.scale = d3.event.scale;
        currentTransform.translate = d3.event.translate;
        drawCanvasEdges();
        drawDensityLayer();
      })))
      .on("dblclick.zoom", null)
      .append("g")

    // Draws all links onto the canvas layer, matching the SVG group's current
    // pan/zoom transform. No-ops when the graph is small enough to stay on SVG.
    function drawCanvasEdges() {
      if (!useCanvasEdges || !ctx || !edgesVisible) return;

      var sc = currentTransform.scale;
      var tx = currentTransform.translate[0];
      var ty = currentTransform.translate[1];

      // Compute viewport bounds in graph-space so we can skip edges whose
      // both endpoints are well outside the visible area (cheap early-out).
      var vpMargin = 20 / sc; // a small buffer in graph units
      var vpMinX = (-tx / sc) - vpMargin;
      var vpMaxX = ((canvasEl.width  - tx) / sc) + vpMargin;
      var vpMinY = (-ty / sc) - vpMargin;
      var vpMaxY = ((canvasEl.height - ty) / sc) + vpMargin;

      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
      ctx.setTransform(sc, 0, 0, sc, tx, ty);

      // Batch edges by (strokeStyle + lineWidth + globalAlpha + shadowBlur +
      // dash pattern) to minimise expensive canvas state changes.  Instead of
      // setting style then stroking once per edge, we bucket all edges that
      // share the same style, then set the style once and stroke the whole
      // bucket in a single path.  On a 20 000-edge graph this typically
      // reduces unique state-change sequences from 20 000 to a handful.

      // Bucket map: key → { path points, ctx state }
      // We collect lines per bucket, then replay with a single ctx state set.
      var buckets = {}; // key → { a, lw, sw, sb, sc_str, dash, lines: [[x1,y1,x2,y2],...] }

      var links = graph.links;
      var nLinks = links.length;

      for (var i = 0; i < nLinks; i++) {
        var d = links[i];
        if (!d.source || !d.target || typeof d.source.x !== 'number') continue;

        var sx = d.source.x, sy = d.source.y;
        var ex = d.target.x, ey = d.target.y;

        // Viewport cull: skip if both endpoints are outside on the same side.
        if ((sx < vpMinX && ex < vpMinX) || (sx > vpMaxX && ex > vpMaxX) ||
            (sy < vpMinY && ey < vpMinY) || (sy > vpMaxY && ey > vpMaxY)) continue;

        var baseOpacity = (d.edge_opacity !== undefined && d.edge_opacity !== null) ? d.edge_opacity : 0.6;
        var baseWidth   = (d.edge_width || 1) * edgeWidthMult;
        var col         = d.edge_color || '#999';
        var dashStyle   = d.edge_style;

        var alpha, lw, shadowBlur, shadowColor;

        if (highlightedNodeIndex !== null) {
          var isConnected = highlightedComponentSet
            ? (highlightedComponentSet[d.source.index] && highlightedComponentSet[d.target.index])
            : (d.source.index === highlightedNodeIndex || d.target.index === highlightedNodeIndex);
          if (isConnected) {
            // Interpolate width boost and blur by glowStrength (0 = no glow).
            var glowW = 1 + (EDGE_GLOW_WIDTH_MULT - 1) * glowStrength;
            alpha = 1; lw = baseWidth * glowW;
            shadowBlur = EDGE_GLOW_CANVAS_BLUR * glowStrength;
            shadowColor = glowStrength > 0 ? EDGE_GLOW_COLOR : '';
          } else {
            alpha = NEIGHBOR_DIM_OPACITY; lw = baseWidth;
            shadowBlur = 0; shadowColor = '';
          }
        } else {
          alpha      = statHighlightActive ? Math.min(1, baseOpacity * EDGE_HIGHLIGHT_OPACITY_MULT) : baseOpacity;
          lw         = statHighlightActive ? baseWidth * EDGE_HIGHLIGHT_WIDTH_MULT : baseWidth;
          shadowBlur = 0; shadowColor = '';
        }

        // Round to 2 decimal places for bucketing to avoid float key explosion.
        var key = col + '|' + (Math.round(alpha * 100)) + '|' + (Math.round(lw * 100)) +
                  '|' + shadowBlur + '|' + (shadowColor || '') + '|' + (dashStyle || '');
        if (!buckets[key]) {
          buckets[key] = { col: col, alpha: alpha, lw: lw,
                           shadowBlur: shadowBlur, shadowColor: shadowColor,
                           dash: dashStyle === 'dashed' ? [6, 3] : dashStyle === 'dotted' ? [1.5, 3] : [],
                           lines: [] };
        }
        buckets[key].lines.push(sx, sy, ex, ey);
      }

      // Replay each bucket as a single compound path — one state setup, one stroke.
      for (var key in buckets) {
        var b = buckets[key];
        ctx.strokeStyle  = b.col;
        ctx.globalAlpha  = b.alpha;
        ctx.lineWidth    = b.lw;
        ctx.shadowBlur   = b.shadowBlur;
        ctx.shadowColor  = b.shadowColor || '';
        ctx.setLineDash(b.dash);

        ctx.beginPath();
        var pts = b.lines;
        for (var j = 0, jn = pts.length; j < jn; j += 4) {
          ctx.moveTo(pts[j],     pts[j + 1]);
          ctx.lineTo(pts[j + 2], pts[j + 3]);
        }
        ctx.stroke();
      }

      ctx.restore();
    }

    // Bins the currently visible nodes' live (x, y) positions into a coarse
    // grid over their bounding box. O(nodes) — cheap enough to recompute
    // every tick, unlike the edge count this was never the bottleneck.
    function computeDensityGrid() {
      var nodesData = node.data();
      if (!nodesData.length) return null;

      var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (var i = 0; i < nodesData.length; i++) {
        var nx = nodesData[i].x, ny = nodesData[i].y;
        if (typeof nx !== 'number' || typeof ny !== 'number') continue;
        if (nx < minX) minX = nx;
        if (nx > maxX) maxX = nx;
        if (ny < minY) minY = ny;
        if (ny > maxY) maxY = ny;
      }
      if (minX === Infinity) return null;

      var padX = (maxX - minX) * 0.05 || 20;
      var padY = (maxY - minY) * 0.05 || 20;
      minX -= padX; maxX += padX; minY -= padY; maxY += padY;

      var w = (maxX - minX) || 1;
      var h = (maxY - minY) || 1;
      var cellsX, cellsY;
      if (w >= h) {
        cellsX = densityGridSize;
        cellsY = Math.max(1, Math.round(densityGridSize * h / w));
      } else {
        cellsY = densityGridSize;
        cellsX = Math.max(1, Math.round(densityGridSize * w / h));
      }
      var cellW = w / cellsX;
      var cellH = h / cellsY;

      var grid = new Float32Array(cellsX * cellsY);
      var maxCount = 0;
      for (var j = 0; j < nodesData.length; j++) {
        var d = nodesData[j];
        if (typeof d.x !== 'number' || typeof d.y !== 'number') continue;
        var cx = Math.min(cellsX - 1, Math.max(0, Math.floor((d.x - minX) / cellW)));
        var cy = Math.min(cellsY - 1, Math.max(0, Math.floor((d.y - minY) / cellH)));
        var idx = cy * cellsX + cx;
        grid[idx] += 1;
        if (grid[idx] > maxCount) maxCount = grid[idx];
      }

      return { grid: grid, cellsX: cellsX, cellsY: cellsY, cellW: cellW, cellH: cellH, minX: minX, minY: minY, maxCount: maxCount };
    }

    // t in [0, 1] (relative density) -> fill color. Light mode: yellow -> red
    // heat gradient. Dark mode: single-hue blue, so it reads well against a
    // dark background instead of clashing with it.
    function densityColor(t) {
      if (darkMode) {
        var l = 25 + t * 45; // 25%..70% lightness
        return 'hsl(210, 90%, ' + l + '%)';
      }
      var hue = 60 - t * 60; // 60=yellow -> 0=red
      return 'hsl(' + hue + ', 100%, 50%)';
    }

    // Draws the heatmap: unblurred cells go to an offscreen buffer first,
    // then get composited onto the visible canvas with a single blurred
    // drawImage — much cheaper than blurring each cell individually.
    function drawDensityLayer() {
      if (!densityVisible || !densityCtx) return;
      densityCtx.save();
      densityCtx.setTransform(1, 0, 0, 1, 0, 0);
      densityCtx.clearRect(0, 0, densityCanvasEl.width, densityCanvasEl.height);

      var data = computeDensityGrid();
      if (!data || data.maxCount <= 0) { densityCtx.restore(); return; }

      if (!densityOffscreen) densityOffscreen = document.createElement('canvas');
      densityOffscreen.width = densityCanvasEl.width;
      densityOffscreen.height = densityCanvasEl.height;
      var offCtx = densityOffscreen.getContext('2d');
      offCtx.clearRect(0, 0, densityOffscreen.width, densityOffscreen.height);
      offCtx.setTransform(currentTransform.scale, 0, 0, currentTransform.scale, currentTransform.translate[0], currentTransform.translate[1]);

      for (var cy = 0; cy < data.cellsY; cy++) {
        for (var cx = 0; cx < data.cellsX; cx++) {
          var count = data.grid[cy * data.cellsX + cx];
          if (count <= 0) continue;
          var t = count / data.maxCount;
          offCtx.fillStyle = densityColor(t);
          offCtx.globalAlpha = densityOpacity * t;
          offCtx.fillRect(data.minX + cx * data.cellW, data.minY + cy * data.cellH, data.cellW, data.cellH);
        }
      }

      densityCtx.filter = 'blur(' + densityBlur + 'px)';
      densityCtx.drawImage(densityOffscreen, 0, 0);
      densityCtx.filter = 'none';
      densityCtx.restore();
    }


    function applyEdgeVisibility() {
      svg.classed("edges-hidden", !edgesVisible);
      if (useCanvasEdges) {
        if (edgesVisible) {
          d3.select(canvasEl).style("display", null);
          drawCanvasEdges();
        } else {
          if (ctx) ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
          d3.select(canvasEl).style("display", "none");
        }
      } else {
        d3.select(canvasEl).style("display", "none");
      }
    }

    // Builds (or tears down) the SVG <line>/<text> elements for links, or
    // switches to canvas rendering, based on the current edge count. Shared
    // by the initial render and by restart() (slider-driven updates), so the
    // threshold is re-evaluated every time the visible edge set changes.
    function renderLinks() {
      useCanvasEdges = graph.links.length > canvasEdgeThreshold;

      if (useCanvasEdges) {
        // Canvas takes over — drop any SVG link/link-text DOM entirely.
        link = link.data([]);
        link.exit().remove();
        linkText = linkText.data([]);
        linkText.exit().remove();
      } else {
        if (ctx) ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

        link = link.data(graph.links);
        link.exit().remove();
        var linkEnter = link.enter().insert("line", ".node")
          .attr("class", "link")
          .attr('marker-start', function(d) { return 'url(#marker_' + d.marker_start + ')' });
        linkEnter.append("title").text(function(d) { return d.tooltip; });
        link.attr("marker-end", function(d) {
          if (config.directed) { return 'url(#marker_' + d.marker_end + ')' } });
        link.style("stroke-width", function(d) { return (parseFloat(d.edge_width) || 1) * edgeWidthMult; });
        link.style("stroke", function(d) { return d.edge_color; });
        link.style("stroke-dasharray", function(d) { return d.edge_style; });
        link.style("opacity", function(d) { return d.edge_opacity; });

        linkText = linkText.data(graph.links);
        linkText.exit().remove();
        linkText.enter().append("text")
          .attr("class", "link-text")
          .attr("font-size", function(d) { return d.label_fontsize + "px"; })
          .style("fill", function(d) { return d.label_color; })
          .style("font-family", "Arial")
          .text(function(d) { return d.label; });
      }

      applyEdgeVisibility();
    }
    
    graphRec = JSON.parse(JSON.stringify(graph));   // Full, unfiltered copy — used by the slider to restore edges later

    // Apply the initial slider threshold BEFORE building any DOM elements.
    // Without this, the browser would create a <line>/<title>/<text> for every
    // single edge (e.g. 100,000+) and immediately delete most of them once the
    // slider filter ran — doubling the work and freezing the page in the meantime.
    (function applyInitialThreshold() {
      var initialThresh = {{ SET_SLIDER }};
      graph.links = graph.links.filter(function(d) { return d.edge_weight > initialThresh; });
    })();

    // node_proba arrives from the server as a STRING (nodes2G() in d3graph.py
    // stringifies every node attribute), including the literal text "nan" for
    // untested nodes. Every other DYNAMIC_STAT_KEYS entry gets silently fixed
    // the first time its radio is selected (recomputeActiveStat() overwrites
    // it with a real client-computed float) — but node_proba can't be
    // recomputed client-side (it depends on the server-side randomization
    // test), so without this it would stay a string forever and fail every
    // `typeof v === 'number'` check downstream (no coloring, no Node Info row).
    graph.nodes.forEach(function(d) {
      if (typeof d.node_proba === 'string') d.node_proba = parseFloat(d.node_proba);
    });

    //Creates the graph data structure out of the json data
    force.nodes(graph.nodes)
      .links(graph.links)
      .start();
    
    // Create empty node/link/link-text selections. renderLinks(), called
    // below, decides whether links go to SVG or canvas and populates
    // link/linkText accordingly.
    var link = svg.selectAll(".link").data([]);
    var linkText = svg.selectAll(".link-text").data([]);
    renderLinks();

    //Do the same with the circles for the nodes
    var node = svg.selectAll(".node")
      .data(graph.nodes)
      .enter().append("g")
      .attr("class", "node")
      .call(drag);
    
    // Right-click handler: release a pinned node back into the simulation (sticky mode only)
    if (sticky) {
      node.on('contextmenu', function(d) {
        d3.event.preventDefault();
        d.fixed = false;
        // Remove pinned visual cue
        d3.select(this).select(".node-shape")
          .style("stroke-dasharray", null)
          .style("stroke-width", function(d) { return d.node_size_edge; });
        tickCount = 0;
        force.resume();
      });
    }
    
    // SINGLE-CLICK HANDLER — recolors/resizes the clicked node AND
    // glows/dims its neighborhood (previously dblclick's job; see
    // nodeClickHandler above).
    {{ CLICK_COMMENT }} node.on('click', nodeClickHandler); // ON CLICK HANDLER

    // Clicking anywhere that ISN'T a node — empty canvas background —
    // clears the highlight. nodeClickHandler calls stopPropagation(), so
    // this only ever fires for genuine background clicks, never as a
    // side-effect of clicking a node. panOrZoomOccurred filters out the
    // trailing click that follows a pan/zoom drag, so panning the view
    // doesn't wipe the highlight.
    container.on('click', function() {
      if (panOrZoomOccurred) { panOrZoomOccurred = false; return; }
      clearNeighborHighlight();
    });

    // Append the correct shape per node (circle, ellipse, rect, triangle, etc.)
    appendShape(node);
    
    // Search highlight rings — two concentric circles behind each node,
    // made visible via the .search-hit CSS class on the parent <g>.
    // They live in graph-space (same SVG coordinate system as nodes) and
    // are repositioned every tick alongside node shapes in updatePositions().
    node.each(function() {
      var g = d3.select(this);
      var rings = g.insert('g', ':first-child').attr('class', 'search-rings');
      rings.append('circle').attr('class', 'search-ring search-ring-border');
      rings.append('circle').attr('class', 'search-ring search-ring-yellow');
    });

    // Text in nodes
    node.append("text")
      .attr("dx",  function(d) { return config.node_text_inside ? 0 : 10; })
      .attr("dy", ".35em")
      .attr("text-anchor", function(d) { return config.node_text_inside ? "middle" : "start"; })
      .text(function(d) { return d.node_name; }) // NODE-TEXT
      .style("font-size", function(d) {
        if (config.node_text_inside) {
          // Auto-shrink font so the label fits within the circle diameter
          var r = parseFloat(d.node_size) || 8;
          var label = d.node_name || "";
          // Approximate: 0.6 * fontsize ≈ char width; fit label in 2*r with some padding
          var maxFontSize = parseFloat(d.node_fontsize) || 12;
          var fitSize = Math.min(maxFontSize, (1.8 * r) / Math.max(label.length * 0.6, 1));
          return Math.max(fitSize, 6) + "px";
        }
        return d.node_fontsize + "px"; // NODE FONT SIZE
      })
      .style("fill", function(d) {return d.node_fontcolor;}) // NODE FONT COLOR
      .style("font-family", "monospace")
      .style("pointer-events", "none");
    
    let showInHover = ["node_tooltip"]; // Tooltip
    node.append("title")
        .text((d) => Object.keys(d)
            .filter((key) => showInHover.indexOf(key) !== -1)
            .map((key) => `${d[key]}`)
            .join('\n')
        )
    
    //Now we are giving the SVGs co-ordinates - the force layout is generating the co-ordinates which this code is using to update the attributes of the SVG elements
    // Draws nodes/links/labels at their current (d.x, d.y). Called every
    // force tick, and also directly by static layouts (circular/grid) that
    // set positions once instead of simulating — those need a render call
    // since there's no tick to trigger it.
    function updatePositions() {
      if (useCanvasEdges) {
        drawCanvasEdges();
      } else {
        link.attr("x1", function(d) { return d.source.x; })
          .attr("y1", function(d) { return d.source.y; })
          .attr("x2", function(d) { return d.target.x; })
          .attr("y2", function(d) { return d.target.y; });
      }

      // Position each shape according to its SVG element type:
      //   circle / ellipse  →  cx / cy attributes
      //   path              →  transform translate(x, y)
      // Scoped to the bound `node` selection instead of re-querying the
      // entire DOM every tick (was: d3.selectAll(".node-shape")).
      // nodeSizeMult is applied here for position-independent shapes (path),
      // and through renderStatStyling / applyNodeSizeScale for radius attrs.
      node.select(".node-shape").each(function(d) {
        var el  = d3.select(this);
        var tag = this.tagName.toLowerCase();
        if (tag === 'circle' || tag === 'ellipse') {
          el.attr("cx", d.x).attr("cy", d.y);
        } else {
          el.attr("transform", "translate(" + d.x + "," + d.y + ")");
        }
      });

      // Search ring positions — cheap: two attr sets per node per tick.
      node.select('.search-rings').each(function(d) {
        var r = (parseFloat(d.node_size) || 8) * nodeSizeMult + 5;
        d3.select(this).selectAll('.search-ring').attr('cx', d.x).attr('cy', d.y).attr('r', r);
      });

      // Scoped to node labels only (was: d3.selectAll("text"), which also
      // re-matched every link-text element on every tick).
      node.select("text").attr("x", function(d) { return d.x; })
        .attr("y", function(d) { return d.y; })
      linkText.attr("x", function(d) { return (d.source.x + d.target.x) / 2; })  // ADD TEXT ON THE EDGES (PART 2/2)
        .attr("y", function(d) { return (d.source.y + d.target.y) / 2; })
        .attr("text-anchor", "middle");

      if (densityVisible) drawDensityLayer();
    }

    // One-shot pass to apply the visual scale multipliers to all SVG nodes and
    // edges without touching positions.  Called when a slider changes, not
    // every tick — so the cost is negligible compared to the tick loop.
    function applyVisualScaleMultipliers() {
      // Node sizes
      node.select(".node-shape").each(function(d) {
        var el  = d3.select(this);
        var tag = this.tagName.toLowerCase();
        var baseR = parseFloat(d.node_size) || 8;
        // Also factor in any stat-driven scaling that renderStatStyling applied.
        var statScale = 1;
        if (currentStatKey && currentStatKey !== 'network_clustering') {
          var v = d[currentStatKey + '_colorNorm'];
          if (typeof v === 'number' && !isNaN(v)) {
            var isSignificance = (currentStatKey === 'node_proba');
            var sizeVal = isSignificance ? (1 - (d[currentStatKey] || 0)) : v;
            statScale = 1.2 + sizeVal * 1.3;
          }
        }
        var r = baseR * nodeSizeMult * statScale;
        if (tag === 'circle') {
          el.attr('r', r);
        } else if (tag === 'ellipse') {
          el.attr('rx', r * 1.6).attr('ry', r);
        } else if (tag === 'path') {
          el.attr('d', shapePathD(d.node_marker, r));
        }
      });

      // Search ring radii
      node.select('.search-rings').each(function(d) {
        var r = (parseFloat(d.node_size) || 8) * nodeSizeMult + 5;
        d3.select(this).selectAll('.search-ring').attr('r', r);
      });

      // SVG edge widths
      if (!useCanvasEdges) {
        link.style("stroke-width", function(d) {
          var w = parseFloat(d.edge_width) || 1;
          w *= edgeWidthMult;
          if (statHighlightActive) w *= EDGE_HIGHLIGHT_WIDTH_MULT;
          return w;
        });
      } else {
        drawCanvasEdges();
      }
    }

    force.on("tick", function() {
      // Auto-stop after maxTicks so a large graph doesn't keep re-running
      // collision detection / layout math for thousands of frames while
      // settling. maxTicks <= 0 disables the cap (run to natural cooldown).
      if (maxTicks > 0 && ++tickCount > maxTicks) {
        force.stop();
        return;
      }

      updatePositions();
      node.each(collide(config.collision)); //COLLISION DETECTION. High means a big fight to get untouchable nodes (default=0.5)

  });

  // --------- MARKER FOR EDGE ENDINGS -----------

  var data_marker = [
    { id: 0, name: 'circle', path: 'M 0, 0  m -5, 0  a 5,5 0 1,0 10,0  a 5,5 0 1,0 -10,0', viewbox: '-6 -6 12 12' }
  , { id: 1, name: 'square', path: 'M 0,0 m -5,-5 L 5,-5 L 5,5 L -5,5 Z', viewbox: '-5 -5 10 10' }
  , { id: 2, name: 'arrow', path: 'M 0,0 m -5,-5 L 5,0 L -5,5 Z', viewbox: '-5 -5 10 10' }
  , { id: 3, name: 'stub', path: 'M 0,0 m -1,-5 L 1,-5 L 1,5 L -1,5 Z', viewbox: '-1 -5 2 10' }
  ]

  svg.append("defs").selectAll("marker")
    .data(data_marker)
    .enter()
    .append('svg:marker')
      .attr('id', function(d){ return 'marker_' + d.name})
      .attr('markerHeight', 10)
      .attr('markerWidth', 10)
      .attr("markerUnits", "userSpaceOnUse")                   // Fix marker width
      .attr('orient', 'auto')
      .attr('refX', 15)                                        // Offset marker-end
      .attr('refY', 0)
      .attr('viewBox', function(d){ return d.viewbox })
      .append('svg:path')
        .attr('d', function(d){ return d.path })               // Marker type
        .style("fill", '#808080')                              // Marker color
        .style("stroke", '#808080')                            // Marker edge-color
        .style("opacity", 0.95)                                // Marker opacity
        .style("stroke-width", 1);                             // Marker edge thickness

  // --------- END MARKER -----------


  // collision detection
  // Optimisation: build the quadtree ONCE per tick (stored in _collideQuadtree)
  // rather than once per visited node.  On a 5 000-node graph this alone cuts
  // the per-tick cost of collision from O(N² log N) rebuilds to one O(N log N)
  // build + O(N log N) queries.
  var padding = 1; // separation between circles

  function collide(alpha) {
    // Rebuild the shared quadtree only when we have advanced to a new tick.
    if (_collideTickId !== tickCount) {
      _collideQuadtree = d3.geom.quadtree(graph.nodes);
      _collideTickId   = tickCount;
    }
    var quadtree = _collideQuadtree;
    return function(d) {
      // Use the node's actual rendered radius (scaled by nodeSizeMult) so
      // collision boundaries match what the user sees on screen.
      var r  = (parseFloat(d.node_size) || 8) * nodeSizeMult;
      var rb = r * 2 + padding;
      var nx1 = d.x - rb, nx2 = d.x + rb,
          ny1 = d.y - rb, ny2 = d.y + rb;
      quadtree.visit(function(quad, x1, y1, x2, y2) {
        if (quad.point && (quad.point !== d)) {
          var x = d.x - quad.point.x,
              y = d.y - quad.point.y,
              l = Math.sqrt(x * x + y * y);
          if (l < rb) {
            l = (l - rb) / l * alpha;
            d.x -= x *= l;
            d.y -= y *= l;
            quad.point.x += x;
            quad.point.y += y;
          }
        }
        return x1 > nx2 || x2 < nx1 || y1 > ny2 || y2 < ny1;
      });
    };
  }
  // collision detection end


  //Create an array logging what is connected to what
  var linkedByIndex = {};
  // Adjacency list (index -> array of directly-connected neighbor indices,
  // both directions) built alongside linkedByIndex. linkedByIndex answers
  // "are these two specific nodes linked?" in O(1); this answers "who are
  // this node's neighbors?" in O(degree), which is what a connected-
  // component BFS/DFS needs — walking linkedByIndex directly would mean an
  // O(nodes) scan per node visited.
  var adjacencyList = [];
  // Rebuilds linkedByIndex from the CURRENT graph.links (i.e. whatever
  // survives the weight-threshold slider right now). It used to be built
  // once here at setup and never touched again, which meant neighboring()
  // could report stale connectivity after any slider change. Cheap (O(E)),
  // so it's fine to call before every click-highlight rather than trying to
  // keep a cache in sync with every place graph.links gets mutated.
  function rebuildLinkedByIndex() {
    linkedByIndex = {};
    adjacencyList = new Array(graph.nodes.length);
    for (var i = 0; i < graph.nodes.length; i++) {
      linkedByIndex[i + "," + i] = 1;
      adjacencyList[i] = [];
    }
    graph.links.forEach(function(d) {
      var s = (d.source && d.source.index !== undefined) ? d.source.index : d.source;
      var t = (d.target && d.target.index !== undefined) ? d.target.index : d.target;
      linkedByIndex[s + "," + t] = 1;
      adjacencyList[s].push(t);
      adjacencyList[t].push(s);
    });
  }
  rebuildLinkedByIndex();

  // Breadth-first walk of adjacencyList from startIndex, treating edges as
  // undirected (matches linkedByIndex's bidirectional lookups elsewhere) —
  // returns every node index reachable from startIndex, i.e. its whole
  // connected component, as an object keyed by index for O(1) membership
  // checks. Only called once per click (from applyNeighborHighlightStyling),
  // not per-frame, so an O(V+E) walk is cheap even on large graphs.
  function getConnectedComponent(startIndex) {
    var visited = {};
    visited[startIndex] = true;
    var queue = [startIndex];
    while (queue.length) {
      var current = queue.shift();
      var neighbors = adjacencyList[current] || [];
      for (var i = 0; i < neighbors.length; i++) {
        var n = neighbors[i];
        if (!visited[n]) {
          visited[n] = true;
          queue.push(n);
        }
      }
    }
    return visited;
  }

  // Applies (or clears) the click-highlight dim/glow treatment based on the
  // current value of highlightedNodeIndex. Expected to run AFTER
  // renderStatStyling() has (re)established the base look, since it only
  // overlays on top of that — when nothing is highlighted it just resets
  // node (g) opacity back to resting, since renderStatStyling() already
  // handles everything else (including clearing any glow filter).
  function applyNeighborHighlightStyling() {
    if (highlightedNodeIndex === null) {
      highlightedComponentSet = null;
      node.style("opacity", 0.95);
      if (useCanvasEdges) drawCanvasEdges();
      return;
    }

    var centerIndex = highlightedNodeIndex;
    highlightedComponentSet = highlightFullNetwork ? getConnectedComponent(centerIndex) : null;

    node.style("opacity", function(o) {
      if (highlightedComponentSet) {
        return highlightedComponentSet[o.index] ? 1 : NEIGHBOR_DIM_OPACITY;
      }
      return (linkedByIndex[centerIndex + "," + o.index] || linkedByIndex[o.index + "," + centerIndex]) ? 1 : NEIGHBOR_DIM_OPACITY;
    });

    // SVG-mode edges — no-op selection when canvas mode has emptied it;
    // drawCanvasEdges() below covers that case instead.
    link.each(function(o) {
      var isConnected = highlightedComponentSet
        ? (highlightedComponentSet[o.source.index] && highlightedComponentSet[o.target.index])
        : (o.source.index === centerIndex || o.target.index === centerIndex);
      var el = d3.select(this);
      if (isConnected) {
        var w = (parseFloat(o.edge_width) || 1) * edgeWidthMult;
        var glowW = 1 + (EDGE_GLOW_WIDTH_MULT - 1) * glowStrength;
        el.style("opacity", 1)
          .style("stroke-width", w * glowW);
        if (glowStrength > 0) {
          var b1 = (3 * glowStrength).toFixed(2);
          var b2 = (6 * glowStrength).toFixed(2);
          el.style("filter", 'drop-shadow(0 0 ' + b1 + 'px ' + EDGE_GLOW_COLOR + ') drop-shadow(0 0 ' + b2 + 'px ' + EDGE_GLOW_COLOR + ')');
        } else {
          el.style("filter", null);
        }
      } else {
        el.style("opacity", NEIGHBOR_DIM_OPACITY).style("filter", null);
      }
    });

    if (useCanvasEdges) drawCanvasEdges();
  }

  // Clears the click-highlight entirely — used for "click on empty
  // background" (see container.on('click', ...) below) and whenever the
  // network/stat changes underneath an active highlight (restart(), stat
  // radio change), since a highlight computed against the old edge set
  // could otherwise linger and go stale.
  function clearNeighborHighlight() {
    if (highlightedNodeIndex === null) return;
    highlightedNodeIndex = null;
    renderStatStyling(); // undoes the dim/glow AND any per-node click color/size override
    node.select(".node-shape")
      .style("stroke-dasharray", function(d) { return (sticky && d.fixed) ? "4,2" : null; });
    applyNeighborHighlightStyling();
    renderNodeInfoPlaceholder();
  }

  // O(1) datum lookup by .index — used by history navigation and by the
  // Node Info panel's connection links, neither of which have a DOM click
  // event to read a datum off of. Built once: node count never changes
  // after initial render (only which edges are visible does), so this
  // never goes stale the way linkedByIndex could.
  var nodeByIndex = {};
  node.each(function(d) { nodeByIndex[d.index] = d; });

  // Core selection logic, shared by an actual SVG node click and by
  // programmatic navigation (Node Info panel connection links, back/forward
  // history) that has no click event/`this` to work from. Always (re)applies
  // the highlight to `datum` — unlike the old toggle-on-click behavior, this
  // never clears; toggling off on a repeat click is handled by the caller
  // (nodeClickHandler) so history navigation can't accidentally deselect.
  function applySelection(datum, domNode) {
    renderStatStyling();
    node.select(".node-shape")
      .style("stroke-dasharray", function(d) { return (sticky && d.fixed) ? "4,2" : null; });

    rebuildLinkedByIndex();
    highlightedNodeIndex = datum.index;
    applyNeighborHighlightStyling();

    // Apply click styling only to the selected node. This runs LAST and
    // touches only this one shape's fill/stroke/size, so nothing above (the
    // base-style restore or the neighbor highlight, which only ever touch
    // opacity/width/filter) can overwrite it — the selected node reliably
    // ends up showing its underlying node_color, regardless of which
    // network statistic is currently active.
    var targetNode = domNode;
    if (!targetNode) {
      node.each(function(o) { if (o.index === datum.index) targetNode = this; });
    }
    if (targetNode) {
      var clickedShape = d3.select(targetNode).select(".node-shape");
      clickedShape
        .style("fill", {{ CLICK_FILL }})
        .style("stroke", "{{ CLICK_STROKE }}")
        .style("stroke-width", {{ CLICK_STROKEW }});

      var shapeNode = clickedShape.node();
      if (shapeNode) {
        var tag = shapeNode.tagName.toLowerCase();
        clickedShape.each(function(d) {
          var el = d3.select(this);
          var baseR = parseFloat(d.node_size) || 8;
          var statValue = currentStatKey ? d[currentStatKey] : null;
          var hasStatValue = currentStatKey && typeof statValue === "number" && !isNaN(statValue);
          var statScale = hasStatValue ? 1.2 + statValue * 1.3 : 1;
          var clickScale = statScale * {{ CLICK_SIZE }} * nodeSizeMult;

          if (tag === "circle") {
            el.attr("r", baseR * clickScale);
          } else if (tag === "ellipse") {
            el.attr("rx", baseR * 1.6 * clickScale).attr("ry", baseR * clickScale);
          } else if (tag === "path") {
            el.attr("d", shapePathD(d.node_marker, baseR * clickScale));
          }
        });
      }
    }

    renderNodeInfoPanel(datum);
  }

  // ---- NODE INFO PANEL: browser-style back/forward history ----
  // nodeInfoHistory holds node .index values in visit order; nodeInfoHistoryPos
  // is where we currently are in it. Visiting a NEW node (graph click or a
  // connection link, not Back/Forward) truncates any "forward" entries past
  // the current position, exactly like browser history does after following
  // a fresh link from a page you'd navigated back to.
  var nodeInfoHistory = [];
  var nodeInfoHistoryPos = -1;

  function navigateNodeInfo(datum, domNode, fromHistory) {
    if (!fromHistory) {
      nodeInfoHistory = nodeInfoHistory.slice(0, nodeInfoHistoryPos + 1);
      nodeInfoHistory.push(datum.index);
      nodeInfoHistoryPos = nodeInfoHistory.length - 1;
    }
    applySelection(datum, domNode);
    updateNodeInfoNavButtons();
  }

  function nodeInfoGoBack() {
    if (nodeInfoHistoryPos <= 0) return;
    nodeInfoHistoryPos--;
    navigateNodeInfo(nodeByIndex[nodeInfoHistory[nodeInfoHistoryPos]], null, true);
  }
  function nodeInfoGoForward() {
    if (nodeInfoHistoryPos >= nodeInfoHistory.length - 1) return;
    nodeInfoHistoryPos++;
    navigateNodeInfo(nodeByIndex[nodeInfoHistory[nodeInfoHistoryPos]], null, true);
  }
  function updateNodeInfoNavButtons() {
    var backBtn = document.getElementById('nodeInfoBack');
    var fwdBtn = document.getElementById('nodeInfoForward');
    if (backBtn) backBtn.disabled = nodeInfoHistoryPos <= 0;
    if (fwdBtn) fwdBtn.disabled = nodeInfoHistoryPos >= nodeInfoHistory.length - 1;
  }
  var nodeInfoBackBtn = document.getElementById('nodeInfoBack');
  var nodeInfoForwardBtn = document.getElementById('nodeInfoForward');
  if (nodeInfoBackBtn) nodeInfoBackBtn.addEventListener('click', nodeInfoGoBack);
  if (nodeInfoForwardBtn) nodeInfoForwardBtn.addEventListener('click', nodeInfoGoForward);
  updateNodeInfoNavButtons();

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, function(c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function nodeInfoRow(label, value) {
    return '<div class="node-info-row"><span class="node-info-label">' + escapeHtml(label) +
      '</span><span class="node-info-value">' + escapeHtml(value) + '</span></div>';
  }

  var STAT_LABELS = {
    node_proba: 'Significance',
    node_pagerank: 'PageRank',
    node_hits_hub: 'HITS (Hub)',
    node_hits_authority: 'HITS (Authority)',
    node_degree: 'Degree',
    node_degree_centrality: 'Degree Centrality',
    node_closeness_centrality: 'Closeness Centrality',
    node_betweenness_centrality: 'Betweenness Centrality'
  };

  function renderNodeInfoPlaceholder() {
    var contentEl = document.getElementById('nodeInfoContent');
    if (contentEl) contentEl.innerHTML = '<div class="node-info-placeholder">Click a node to see its details.</div>';
  }

  // Renders name/label/tooltip/group/stat scores, then the current 1-hop
  // connections (from graph.links — i.e. whatever the weight-threshold
  // slider currently shows) as clickable links that re-run this same
  // navigation, so drilling through the network from the panel works
  // exactly like clicking nodes in the graph.
  function renderNodeInfoPanel(datum) {
    var contentEl = document.getElementById('nodeInfoContent');
    if (!contentEl) return;

    // Panels default to collapsed now, so pop this one open on selection —
    // otherwise the content renders behind a closed title bar and clicking
    // a node would look like it did nothing.
    var nodeInfoPanelEl = document.getElementById('nodeInfoPanel');
    if (nodeInfoPanelEl && nodeInfoPanelEl.classList.contains('collapsed')) {
      nodeInfoPanelEl.classList.remove('collapsed');
      if (typeof positionSidePanels === 'function') positionSidePanels();
    }

    var html = '';
    html += nodeInfoRow('Name', datum.name);
    html += nodeInfoRow('Label', datum.node_name);
    if (datum.node_tooltip) html += nodeInfoRow('Tooltip', datum.node_tooltip);
    // '-1' is the sentinel this pipeline uses for "no clustering computed" — skip it.
    if (datum.group !== undefined && datum.group !== null && String(datum.group) !== '-1' && String(datum.group) !== '') {
      html += nodeInfoRow('Group', datum.group);
    }

    var statRows = '';
    DYNAMIC_STAT_KEYS.forEach(function(key) {
      if (key === 'node_proba') return; // shown separately below, not part of Statistics
      var v = datum[key];
      if (typeof v === 'number' && !isNaN(v)) {
        statRows += nodeInfoRow(STAT_LABELS[key] || key, (key === 'node_degree') ? v.toFixed(0) : v.toFixed(2));
      }
    });
    if (statRows) html += '<div class="node-info-section-title">Statistics</div>' + statRows;

    // Significance: only present for nodes network_significance() actually
    // tested (untested nodes carry NaN from the server), so this section is
    // omitted entirely rather than showing a misleading value.
    var proba = datum.node_proba;
    if (typeof proba === 'number' && !isNaN(proba)) {
      html += '<div class="node-info-section-title">Significance</div>' +
        nodeInfoRow('p-value', proba.toFixed(3)) +
        nodeInfoRow('Significant (α=' + SIGNIFICANCE_ALPHA + ')', proba < SIGNIFICANCE_ALPHA ? 'Yes' : 'No');
    }

    var connected = [];
    var seen = {};
    graph.links.forEach(function(l) {
      var other = null;
      if (l.source.index === datum.index) other = l.target;
      else if (l.target.index === datum.index) other = l.source;
      if (other && !seen[other.index]) { seen[other.index] = true; connected.push(other); }
    });

    html += '<div class="node-info-section-title">Connections (' + connected.length + ')</div>';
    if (connected.length) {
      html += '<ul class="node-info-connections">';
      connected.forEach(function(o) {
        html += '<li><a href="#" class="node-info-connection-link" data-node-index="' + o.index + '">' +
          escapeHtml(o.node_name || o.name || ('Node ' + o.index)) + '</a></li>';
      });
      html += '</ul>';
    } else {
      html += '<div class="node-info-placeholder">No connections at the current threshold.</div>';
    }

    contentEl.innerHTML = html;
    contentEl.querySelectorAll('.node-info-connection-link').forEach(function(a) {
      a.addEventListener('click', function(e) {
        e.preventDefault();
        var target = nodeByIndex[parseInt(this.getAttribute('data-node-index'), 10)];
        if (target) navigateNodeInfo(target, null, false);
      });
    });
  }
  renderNodeInfoPlaceholder();

  // SINGLE-CLICK HANDLER: recolors/resizes the clicked node, highlights its
  // directly-connected edges with a glow while dimming everything else, and
  // populates the Node Info panel. Clicking a different node re-targets the
  // selection (and pushes it onto the Node Info history); clicking the
  // currently-selected node again, or clicking empty background (see
  // container.on('click', ...) below), clears it.
  function nodeClickHandler() {
    // Stop this click from bubbling up to the background "clear highlight"
    // listener on `container` — otherwise every node click would immediately
    // clear the highlight it just set.
    d3.event.stopPropagation();

    var clickedDatum = d3.select(this).node().__data__;
    if (highlightedNodeIndex === clickedDatum.index) {
      clearNeighborHighlight();
    } else {
      navigateNodeInfo(clickedDatum, this, false);
    }
  }


  //adjust threshold
  function threshold() {
    let thresh = this.value;

    // Reflect the current slider value in the header label. Kept inside
    // threshold() itself (not a separate handler) so it stays in sync with
    // every path that sets the network state: the initial load call below,
    // and the "change" listener — no risk of the two drifting apart.
    var thresholdValueEl = document.getElementById('thresholdValue');
    if (thresholdValueEl) thresholdValueEl.textContent = thresh;

    graph.links.splice(0, graph.links.length);
    linkText = linkText.data([]);   // CLEAR EDGE-LABELS: Clear the linkText selection
    linkText.exit().remove();       // CLEAR EDGE-LABELS: Clear the linkText elements from the DOM

    for (var i = 0; i < graphRec.links.length; i++) {
      if (graphRec.links[i].edge_weight > thresh) {
        graph.links.push(graphRec.links[i]);
      }
    }
    restart();
  }

  // Set the initial value of the slider to the user-defined threshold, and
  // initialize the network state at that threshold. The slider element may
  // not exist (show_slider=False, or no usable weight range to slide over),
  // so fall back to a plain object carrying the same value threshold()
  // expects via `this`, rather than letting a missing element throw and
  // abort the rest of this function's setup.
  var thresholdSliderInit = document.getElementById('thresholdSlider');
  if (thresholdSliderInit) {
    thresholdSliderInit.value = {{ SET_SLIDER }};
    threshold.call(thresholdSliderInit);
    d3.select("#thresholdSlider").on("change", threshold);
  } else {
    threshold.call({ value: {{ SET_SLIDER }} });
  }

  // Live-update the label while dragging, without paying for a full
  // restart() (network refilter + recompute of whichever stat is active)
  // on every intermediate value — that still only happens on "change"
  // (drag release), same as before.
  var thresholdValueLiveEl = document.getElementById('thresholdValue');
  var thresholdSliderEl = document.getElementById('thresholdSlider');
  if (thresholdValueLiveEl && thresholdSliderEl) {
    thresholdSliderEl.addEventListener('input', function() {
      thresholdValueLiveEl.textContent = this.value;
    });
  }

  // Master edges on/off toggle — independent of the weight slider, purely
  // visual, doesn't touch the underlying filtered data.
  var edgeToggleBtn = document.getElementById('edgeToggleButton');
  if (edgeToggleBtn) {
    edgeToggleBtn.addEventListener('click', function() {
      edgesVisible = !edgesVisible;
      edgeToggleBtn.textContent = edgesVisible ? 'Hide Edges' : 'Show Edges';
      applyEdgeVisibility();
    });
  }

  // Density (clustering heatmap) layer toggle.
  var densityToggleBtn = document.getElementById('densityToggleButton');
  var densityPanelEl = document.getElementById('densityPanel');
  if (densityToggleBtn) {
    densityToggleBtn.addEventListener('click', function() {
      densityVisible = !densityVisible;
      densityToggleBtn.textContent = densityVisible ? 'Hide Density' : 'Show Density';
      d3.select(densityCanvasEl).style("display", densityVisible ? null : "none");
      if (densityVisible) {
        drawDensityLayer();
      } else {
        densityCtx.setTransform(1, 0, 0, 1, 0, 0);
        densityCtx.clearRect(0, 0, densityCanvasEl.width, densityCanvasEl.height);
      }
      // The density tuning panel (grid size / blur / opacity) is only
      // useful while the layer is actually visible.
      if (densityPanelEl) densityPanelEl.style.display = densityVisible ? '' : 'none';
      // Re-stack the remaining side panels now that one changed size/visibility.
      if (typeof positionSidePanels === 'function') positionSidePanels();
    });
    // Reflect the initial show_density state on load, in case it started true.
    if (densityPanelEl) densityPanelEl.style.display = densityVisible ? '' : 'none';
  }



  // Called from the dark-mode toggle (outside this function's scope, in the
  // page's own script) so the density color scheme switches live instead of
  // only reflecting whatever mode the page loaded in.
  window.d3graphSetDarkMode = function(isDark) {
    darkMode = !!isDark;
    if (densityVisible) drawDensityLayer();
  };

  // ---- DYNAMIC STAT RECOMPUTATION ----
  // PageRank / HITS / degree / closeness / betweenness centrality arrive
  // precomputed server-side (networkx), since that's the only graph that
  // exists at render time. But the weight-threshold slider changes which
  // edges are actually "in" the network, and a statistic computed on
  // since-removed edges is stale. So these are recomputed client-side from
  // graph.links (the currently filtered edge set) every time
  // applyStatStyling() runs — i.e. on stat selection AND on every slider
  // change (restart() -> applyStatStyling()) — overwriting d[<stat key>]
  // on each node so the rest of the styling pipeline needs no changes.
  var DYNAMIC_STAT_KEYS = ['node_proba', 'node_pagerank', 'node_hits_hub', 'node_hits_authority',
    'node_degree', 'node_degree_centrality', 'node_closeness_centrality', 'node_betweenness_centrality'];

  // Adjacency built fresh from the CURRENT graph.nodes/graph.links.
  //
  // IMPORTANT: this always follows edges source -> target, never
  // symmetrized — regardless of config.directed. config.directed only
  // controls whether arrowheads are drawn (it's a display setting); the
  // underlying graph object these stats need to match is the one built
  // server-side by make_graph(), which is unconditionally an nx.DiGraph
  // (see d3graph.py). Treating the network as undirected here (as an
  // earlier version of this code did whenever config.directed was false,
  // which is also the default) was the actual bug behind mismatched
  // HITS hub/authority and skewed degree/closeness/betweenness scores —
  // it silently added a reverse edge for every edge, which networkx's
  // computation never does.
  function buildAdjacency() {
    var indices = graph.nodes.map(function(d) { return d.index; });
    var out = {}, inn = {};
    indices.forEach(function(i) { out[i] = []; inn[i] = []; });

    graph.links.forEach(function(l) {
      var s = (l.source && l.source.index !== undefined) ? l.source.index : l.source;
      var t = (l.target && l.target.index !== undefined) ? l.target.index : l.target;
      if (out[s] === undefined || out[t] === undefined) return; // safety
      out[s].push(t);
      inn[t].push(s);
    });

    return { indices: indices, out: out, inn: inn, n: indices.length };
  }

  // Raw degree: total in+out edge count. Distinct from Degree Centrality
  // below, which is this same count divided by (n-1) — a legitimate [0,1]
  // fraction by definition, not a bug, but not what "number of edges" means.
  function computeDegree(adj) {
    var result = {};
    adj.indices.forEach(function(i) {
      result[i] = adj.out[i].length + adj.inn[i].length;
    });
    return result;
  }

  function computeDegreeCentrality(adj) {
    var result = {};
    var n = adj.n;
    adj.indices.forEach(function(i) {
      // Matches networkx's degree_centrality on a DiGraph: total (in + out)
      // degree / (n - 1).
      var deg = adj.out[i].length + adj.inn[i].length;
      result[i] = (n > 1) ? deg / (n - 1) : 0;
    });
    return result;
  }

  function bfsDistances(adj, sourceIdx, neighborsOf) {
    var dist = {};
    dist[sourceIdx] = 0;
    var queue = [sourceIdx];
    var head = 0;
    while (head < queue.length) {
      var u = queue[head++];
      var neighbors = neighborsOf[u];
      for (var k = 0; k < neighbors.length; k++) {
        var v = neighbors[k];
        if (dist[v] === undefined) {
          dist[v] = dist[u] + 1;
          queue.push(v);
        }
      }
    }
    return dist;
  }

  function computeClosenessCentrality(adj) {
    var result = {};
    var n = adj.n;
    adj.indices.forEach(function(i) {
      // networkx's closeness_centrality reverses directed graphs before
      // computing shortest paths, so a node's score reflects how reachable
      // it is FROM the rest of the network (incoming paths), not how far
      // it can reach outward. Traverse via `inn` (in-edges) to match —
      // using `out` here was inverting the metric for any graph with real
      // directionality.
      var dist = bfsDistances(adj, i, adj.inn);
      var reachable = Object.keys(dist).length; // includes i itself
      var totalDist = 0;
      for (var key in dist) totalDist += dist[key];
      if (reachable > 1 && totalDist > 0 && n > 1) {
        // Wasserman-Faust "improved" formula (networkx default): scales by
        // the fraction of the graph actually reached, so a node stuck in a
        // small component doesn't get an inflated score just for being
        // close to the few nodes it can see.
        result[i] = ((reachable - 1) / totalDist) * ((reachable - 1) / (n - 1));
      } else {
        result[i] = 0;
      }
    });
    return result;
  }

  // Brandes' algorithm, unweighted — O(V*E), single pass computes
  // betweenness for every node at once.
  function computeBetweennessCentrality(adj) {
    var n = adj.n;
    var betweenness = {};
    adj.indices.forEach(function(i) { betweenness[i] = 0; });

    adj.indices.forEach(function(s) {
      var S = [];
      var P = {}, sigma = {}, dist = {};
      adj.indices.forEach(function(i) { P[i] = []; sigma[i] = 0; dist[i] = -1; });
      sigma[s] = 1;
      dist[s] = 0;
      var queue = [s];
      var head = 0;
      while (head < queue.length) {
        var v = queue[head++];
        S.push(v);
        var neighbors = adj.out[v];
        for (var k = 0; k < neighbors.length; k++) {
          var w = neighbors[k];
          if (dist[w] < 0) {
            queue.push(w);
            dist[w] = dist[v] + 1;
          }
          if (dist[w] === dist[v] + 1) {
            sigma[w] += sigma[v];
            P[w].push(v);
          }
        }
      }
      var delta = {};
      adj.indices.forEach(function(i) { delta[i] = 0; });
      while (S.length) {
        var w = S.pop();
        for (var k = 0; k < P[w].length; k++) {
          var v = P[w][k];
          delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w]);
        }
        if (w !== s) betweenness[w] += delta[w];
      }
    });

    // Normalize (networkx defaults, normalized=True, directed graph): scale
    // by 1/((n-1)(n-2)) — no halving, since directed pairs (s,t) and (t,s)
    // are distinct and each is only ever visited once as a source here.
    var scale = (n > 2) ? 1 / ((n - 1) * (n - 2)) : 0;
    adj.indices.forEach(function(i) { betweenness[i] = betweenness[i] * scale; });

    return betweenness;
  }

  // Power-iteration PageRank (damping 0.85), with dangling nodes (no
  // out-edges) leaking their rank uniformly to every node, same as
  // networkx's default handling.
  function computePageRank(adj) {
    var n = adj.n;
    if (n === 0) return {};
    var alpha = 0.85, maxIter = 100, tol = 1e-8;
    var rank = {};
    adj.indices.forEach(function(i) { rank[i] = 1 / n; });
    var outDegree = {};
    adj.indices.forEach(function(i) { outDegree[i] = adj.out[i].length; });

    for (var iter = 0; iter < maxIter; iter++) {
      var newRank = {};
      adj.indices.forEach(function(i) { newRank[i] = (1 - alpha) / n; });

      var danglingSum = 0;
      adj.indices.forEach(function(i) { if (outDegree[i] === 0) danglingSum += rank[i]; });
      adj.indices.forEach(function(i) { newRank[i] += alpha * danglingSum / n; });

      adj.indices.forEach(function(u) {
        if (outDegree[u] === 0) return;
        var share = alpha * rank[u] / outDegree[u];
        adj.out[u].forEach(function(v) { newRank[v] += share; });
      });

      var diff = 0;
      adj.indices.forEach(function(i) { diff += Math.abs(newRank[i] - rank[i]); });
      rank = newRank;
      if (diff < tol) break;
    }

    return rank;
  }

  // Power-iteration HITS. Hub and authority are computed together since
  // they're mutually dependent either way.
  function computeHITS(adj) {
    var hub = {}, auth = {};
    adj.indices.forEach(function(i) { hub[i] = 1; auth[i] = 1; });
    var maxIter = 100, tol = 1e-8;

    for (var iter = 0; iter < maxIter; iter++) {
      var newAuth = {};
      adj.indices.forEach(function(i) { newAuth[i] = 0; });
      adj.indices.forEach(function(u) {
        adj.out[u].forEach(function(v) { newAuth[v] += hub[u]; });
      });
      var authNorm = Math.sqrt(adj.indices.reduce(function(s, i) { return s + newAuth[i] * newAuth[i]; }, 0)) || 1;
      adj.indices.forEach(function(i) { newAuth[i] /= authNorm; });

      var newHub = {};
      adj.indices.forEach(function(i) { newHub[i] = 0; });
      adj.indices.forEach(function(u) {
        adj.out[u].forEach(function(v) { newHub[u] += newAuth[v]; });
      });
      var hubNorm = Math.sqrt(adj.indices.reduce(function(s, i) { return s + newHub[i] * newHub[i]; }, 0)) || 1;
      adj.indices.forEach(function(i) { newHub[i] /= hubNorm; });

      var diff = 0;
      adj.indices.forEach(function(i) { diff += Math.abs(newHub[i] - hub[i]) + Math.abs(newAuth[i] - auth[i]); });
      hub = newHub;
      auth = newAuth;
      if (diff < tol) break;
    }

    return { hub: hub, authority: auth };
  }

  // Min-max normalize a {index -> value} map to [0,1] — matches d3graph.py's
  // server-side _normalize_dict() exactly, which is applied uniformly to
  // ALL six stats there. Doing the same here (rather than the previous
  // divide-by-max, and rather than leaving degree/closeness/betweenness
  // unnormalized) keeps the color scale's [0, 0.5, 1] domain fully used
  // regardless of which stat is active or how the slider has filtered the
  // network — a stat whose raw scores are all clustered near 0 (e.g.
  // betweenness on a sparse graph) still stretches across the full range
  // instead of rendering as a single flat color.
  function normalizeMinMax(values, indices) {
    var vmin = Infinity, vmax = -Infinity;
    indices.forEach(function(i) {
      var v = values[i];
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    });
    var range = vmax - vmin;
    var result = {};
    indices.forEach(function(i) {
      result[i] = (range < 1e-12) ? 0 : (values[i] - vmin) / range;
    });
    return result;
  }

  function computeDynamicStatValues(key, adj) {
    switch (key) {
      case 'node_degree_centrality':     return computeDegreeCentrality(adj);
      case 'node_closeness_centrality':  return computeClosenessCentrality(adj);
      case 'node_betweenness_centrality':return computeBetweennessCentrality(adj);
      case 'node_pagerank':              return computePageRank(adj);
      case 'node_hits_hub':              return computeHITS(adj).hub;
      case 'node_hits_authority':        return computeHITS(adj).authority;
      case 'node_degree':                return computeDegree(adj);
      default: return null;
    }
  }

  // Groups nodes into connected components using ONLY the edges currently
  // in `graph.links` — i.e. whatever survives the weight-threshold slider
  // right now. Re-run every time applyStatStyling() is called while
  // 'network_clustering' is the active stat, so the coloring always
  // reflects the live, filtered network rather than a one-time snapshot.
  // Cheap union-find over nodes/links; fine at interactive graph sizes.
  function computeNetworkClusters() {
    var parent = {};
    function find(x) {
      while (parent[x] !== x) {
        parent[x] = parent[parent[x]]; // path halving
        x = parent[x];
      }
      return x;
    }
    function union(a, b) {
      var ra = find(a), rb = find(b);
      if (ra !== rb) parent[ra] = rb;
    }

    graph.nodes.forEach(function(d) { parent[d.index] = d.index; });
    graph.links.forEach(function(l) {
      var s = (l.source && l.source.index !== undefined) ? l.source.index : l.source;
      var t = (l.target && l.target.index !== undefined) ? l.target.index : l.target;
      union(s, t);
    });

    // Re-number component roots to small, dense integers (0, 1, 2, ...) so
    // they map cleanly onto the categorical color scale.
    networkClusters = {};
    var rootToClusterId = {};
    var nextId = 0;
    graph.nodes.forEach(function(d) {
      var root = find(d.index);
      if (!(root in rootToClusterId)) rootToClusterId[root] = nextId++;
      networkClusters[d.index] = rootToClusterId[root];
    });
  }

  // Recolors AND resizes node shapes by the currently selected statistic
  // (reverting to each node's original color/size/opacity when none is
  // selected), and boosts edge width/opacity for readability against the
  // now-emphasized nodes. Handles circle/ellipse/path shapes generically,
  // same approach as the click-to-highlight scaling. Safe to call even if a
  // node is missing the stat (e.g. older data) — falls back to defaults.
  //
  // 'network_clustering' is handled as a variant of this same flow: it has
  // no single [0,1] value to size nodes by (cluster ids are categorical,
  // not a magnitude), so size stays at the default scale, but fill color
  // still comes from the stat — just from the categorical cluster palette
  // instead of statColorScale.
  //
  // PURELY a rendering pass — reads currentStatKey/networkClusters/
  // d[currentStatKey] as they currently stand, without recomputing any of
  // them. Split out from the old combined applyStatStyling() so the click
  // handler can restore this base look cheaply (no re-running PageRank/
  // HITS/betweenness on every click) and so the click highlight override
  // is provably the last thing written to the clicked node's fill.
  function renderStatStyling() {
    var isClustering = (currentStatKey === 'network_clustering');
    statHighlightActive = !!currentStatKey && !isClustering;

    node.select(".node-shape").each(function(d) {
      var el = d3.select(this);
      var tag = this.tagName.toLowerCase();
      var baseR = parseFloat(d.node_size) || 8;
      var v = statHighlightActive ? d[currentStatKey] : null;
      var isSignificance = (currentStatKey === 'node_proba');
      // Coloring/sizing need a [0,1]-ish magnitude. node_proba is already a
      // p-value (meaningfully bounded to [0,1]) so it uses its raw value
      // directly; every other stat uses the *_colorNorm shadow field
      // computed alongside it in recomputeActiveStat() — d[currentStatKey]
      // itself stays untouched/raw so the Node Info panel can show real
      // magnitudes (actual PageRank, actual edge count, etc.) instead of a
      // min-max-stretched 0-1 number.
      var colorV = isSignificance ? v : (statHighlightActive ? d[currentStatKey + '_colorNorm'] : null);
      var hasColorVal = (typeof colorV === 'number' && !isNaN(colorV));
      // node_proba is a p-value: lower = more significant. Size scales off
      // (1 - p) so more significant nodes render larger — color, below, is
      // handled separately via the threshold-based significanceColor().
      var sizeVal = (hasColorVal && isSignificance) ? (1 - colorV) : colorV;
      // 1.2x–2.5x range: even low scorers get a visibility bump, high scorers stand out more.
      var scale = (statHighlightActive && hasColorVal) ? (1.2 + sizeVal * 1.3) : 1;
      // Clustering has no [0,1] magnitude to size by, but it does have a
      // categorical color per component — use that for fill instead of
      // falling back to the node's original color.
      var fillColor = isClustering
        ? clusterColorScale(networkClusters[d.index] % 20)
        : (isSignificance && statHighlightActive)
            // Every node gets a definitive red/blue verdict while Significance
            // is selected — nodes network_significance() never tested (proba
            // is NaN) are treated as p=1 (not significant), landing them at
            // the deep-blue end, rather than keeping their original color.
            ? significanceColor(hasColorVal ? colorV : 1)
            : ((statHighlightActive && hasColorVal) ? statColorScale(colorV) : d.node_color);
      // Bright yellow border on nodes past the significance threshold
      // (p < alpha); every other node (or non-significance stat) keeps its
      // normal configured border color.
      var strokeColor = (statHighlightActive && hasColorVal && isSignificance && colorV < SIGNIFICANCE_ALPHA)
        ? SIGNIFICANCE_BORDER_COLOR
        : d.node_color_edge;

      var scaledR = baseR * scale * nodeSizeMult;
      if (tag === 'circle') {
        el.attr('r', scaledR);
      } else if (tag === 'ellipse') {
        el.attr('rx', scaledR * 1.6).attr('ry', scaledR);
      } else if (tag === 'path') {
        el.attr('d', shapePathD(d.node_marker, scaledR));
      }

      el.style('fill', fillColor)
        .style('stroke', strokeColor)
        .style('opacity', statHighlightActive ? 1 : d.node_opacity)
        .style('stroke-width', statHighlightActive ? (parseFloat(d.node_size_edge) || 1) * 1.5 : d.node_size_edge);
    });

    // SVG-mode edges: bump width/opacity directly on the current selection.
    // Canvas-mode edges read statHighlightActive inside drawCanvasEdges().
    link.style("stroke-width", function(d) {
      var w = (parseFloat(d.edge_width) || 1) * edgeWidthMult;
      return statHighlightActive ? w * EDGE_HIGHLIGHT_WIDTH_MULT : w;
    });
    link.style("opacity", function(d) {
      var o = (d.edge_opacity !== undefined && d.edge_opacity !== null) ? d.edge_opacity : 0.6;
      return statHighlightActive ? Math.min(1, o * EDGE_HIGHLIGHT_OPACITY_MULT) : o;
    });
    // Always clear the glow filter here — the only place that ever sets it
    // is applyNeighborHighlightStyling(), and it re-applies it right after
    // this whenever a node is actually highlighted. Guarantees the glow
    // never gets stuck on an edge after the highlight moves or clears.
    link.style("filter", null);

    // Node label color: cluster color while clustering mode is active (so
    // the label visibly matches its node's cluster), otherwise each node's
    // own configured font color. Always set explicitly (rather than
    // clearing the inline style) so switching away from clustering cleanly
    // restores the original per-node color instead of falling through to
    // the CSS default.
    node.select("text").style("fill", function(d) {
      return isClustering ? clusterColorScale(networkClusters[d.index] % 20) : d.node_fontcolor;
    });

    if (useCanvasEdges) drawCanvasEdges();
  }

  // Recomputes whatever the currently selected stat actually needs
  // (connected components for clustering, or the relevant graph algorithm
  // for PageRank/HITS/degree/closeness/betweenness) from the CURRENT
  // graph.links — i.e. whatever survives the weight-threshold slider right
  // now. Only call this when the network or the selected stat has actually
  // changed (initial render, stat-radio change, slider change); clicking a
  // node doesn't change either, so the click handler calls renderStatStyling()
  // directly instead and skips this.
  function recomputeActiveStat() {
    var isClustering = (currentStatKey === 'network_clustering');
    if (isClustering) computeNetworkClusters();

    if (currentStatKey && DYNAMIC_STAT_KEYS.indexOf(currentStatKey) !== -1) {
      var adj = buildAdjacency();
      var values = computeDynamicStatValues(currentStatKey, adj);
      if (values) {
        var normValues = normalizeMinMax(values, adj.indices);
        graph.nodes.forEach(function(d) {
          d[currentStatKey] = values[d.index];
          d[currentStatKey + '_colorNorm'] = normValues[d.index];
        });
      }
    }
  }

  // Full refresh: recompute + render. Used wherever the network or the
  // selected stat may have changed (initial render, restart() on slider
  // change, stat-radio change).
  function applyStatStyling() {
    recomputeActiveStat();
    renderStatStyling();
  }

  // ---- NODE COLUMNS (input for statistical enrichment, see associations.js) ----
  // Returns { columnName: [value for graph.nodes[0], value for graph.nodes[1], ...] }
  // in the same shape the scatter uses for its per-point properties, so
  // D3BlocksAssociations.enrichment() can consume it directly.
  //   - group  : Louvain cluster (categorical). Prefixed with "g" so a cluster
  //              literally named "0" is not mistaken for the "background"
  //              class by computeSignificance()'s two-category rule.
  //   - marker : node shape (categorical).
  //   - network statistics : recomputed on the CURRENTLY visible edges (the
  //              edge-threshold slider), raw magnitudes (not min-max stretched).
  // Constant columns (fewer than 2 distinct values) are skipped: nothing to test.
  var NODE_COLUMN_STAT_KEYS = ['node_pagerank', 'node_hits_hub', 'node_hits_authority',
    'node_degree_centrality', 'node_closeness_centrality', 'node_betweenness_centrality'];

  // Column definitions. Cheap columns read node attributes; statistic columns
  // are only computed when actually requested, so listing the variables in the
  // Variables panel at load time costs nothing.
  function nodeColumnSpecs() {
    var nodes = graph.nodes;
    var specs = [
      { name: 'group', dtype: 'cat', cheap: true, values: function() {
          return nodes.map(function(d) {
            var g = d.group;
            return (g === undefined || g === null || String(g) === '' || String(g) === '-1') ? undefined : 'g' + g;
          });
      } },
      { name: 'marker', dtype: 'cat', cheap: true, values: function() {
          return nodes.map(function(d) { return d.node_marker; });
      } }
    ];
    NODE_COLUMN_STAT_KEYS.forEach(function(key) {
      specs.push({ name: STAT_LABELS[key], dtype: 'num', key: key });
    });
    return specs;
  }

  function hasVariation(values) {
    var first, seenFirst = false;
    for (var i = 0; i < values.length; i++) {
      var v = values[i];
      if (v === undefined || v === null || v === '' || (typeof v === 'number' && isNaN(v))) continue;
      if (!seenFirst) { first = v; seenFirst = true; }
      else if (v !== first) return true;
    }
    return false;
  }

  // names (optional): only build these columns, e.g. the variables that are
  // checked in the Variables panel, so unchecked statistics are never computed.
  function buildNodeColumns(names) {
    var nodes = graph.nodes;
    var columns = {};
    var adj = null;
    nodeColumnSpecs().forEach(function(spec) {
      if (names && names.indexOf(spec.name) < 0) return;
      var values;
      if (spec.cheap) {
        values = spec.values();
      } else {
        if (!adj) adj = buildAdjacency();
        var stat = computeDynamicStatValues(spec.key, adj);
        if (!stat) return;
        values = nodes.map(function(d) { return stat[d.index]; });
      }
      if (!hasVariation(values)) return;
      columns[spec.name] = values;
    });
    return columns;
  }

  var statRadios = document.querySelectorAll('input[name="statMetric"]');
  if (statRadios.length) {
    statRadios.forEach(function(radio) {
      radio.addEventListener('change', function() {
        currentStatKey = (this.value === 'none') ? null : this.value;
        highlightedNodeIndex = null;
        nodeInfoHistory = [];
        nodeInfoHistoryPos = -1;
        applyStatStyling();
        applyNeighborHighlightStyling(); // resets node (g) opacity — renderStatStyling() never touches it
        renderNodeInfoPlaceholder();
        updateNodeInfoNavButtons();
      });
    });
  }

  // Arranges nodes evenly around a circle. Order follows each node's stable
  // .index (assignment order), not the current force-settled position, so
  // the arrangement is deterministic and doesn't depend on prior layout.
  function layoutCircular() {
    var nodesData = graph.nodes;
    var n = nodesData.length;
    if (!n) return;
    var cx = width / 2, cy = height / 2;
    var r = Math.min(width, height) * 0.4;
    nodesData.forEach(function(d, i) {
      var angle = (i / n) * 2 * Math.PI;
      d.x = d.px = cx + r * Math.cos(angle);
      d.y = d.py = cy + r * Math.sin(angle);
    });
  }

  // Arranges nodes in a roughly-square grid.
  function layoutGrid() {
    var nodesData = graph.nodes;
    var n = nodesData.length;
    if (!n) return;
    var cols = Math.max(1, Math.ceil(Math.sqrt(n)));
    var rows = Math.max(1, Math.ceil(n / cols));
    var spacingX = width / (cols + 1);
    var spacingY = height / (rows + 1);
    nodesData.forEach(function(d, i) {
      var col = i % cols;
      var row = Math.floor(i / cols);
      d.x = d.px = spacingX * (col + 1);
      d.y = d.py = spacingY * (row + 1);
    });
  }

  // Switches between the physics-simulated force layout (default) and
  // static, one-shot arrangements. Static layouts stop the simulation so
  // they don't get pulled back out of shape by ongoing forces; switching
  // back to 'force' just resumes the simulation from wherever nodes
  // currently are.
  function setLayout(layoutName) {
    currentLayout = layoutName;

    if (layoutName === 'force') {
      tickCount = 0;
      force.resume();
      return;
    }

    force.stop();
    if (layoutName === 'circular') {
      layoutCircular();
    } else if (layoutName === 'grid') {
      layoutGrid();
    }
    updatePositions();
  }

  var layoutRadios = document.querySelectorAll('input[name="layoutMode"]');
  if (layoutRadios.length) {
    layoutRadios.forEach(function(radio) {
      radio.addEventListener('change', function() {
        setLayout(this.value);
      });
    });
  }

  // ---- PHYSICS PANEL (charge / collision / link tension sliders) ----
  // Snapshot the values the graph was generated with, so Reset can restore
  // them exactly — not some hardcoded JS default, but whatever was actually
  // passed into show().
  var DEFAULT_CHARGE = config.charge;
  var DEFAULT_COLLISION = config.collision;
  var DEFAULT_LINK_TENSION = (config.link_tension !== undefined && config.link_tension !== null) ? config.link_tension : 1;

  // Only reheats the simulation if the force layout is actually the one
  // active — if a static layout (circular/grid) is selected, the new value
  // is stored and takes effect next time the user switches back to it,
  // rather than yanking them out of the layout they chose.
  function reheatIfForceActive() {
    if (currentLayout === 'force') {
      tickCount = 0;
      force.start();
    }
  }

  function setCharge(value) {
    config.charge = value;
    force.charge(value);
    reheatIfForceActive();
  }
  function setCollision(value) {
    // Read live every tick via node.each(collide(config.collision)) — no
    // force.* setter call needed, just update the value it reads.
    config.collision = value;
    reheatIfForceActive();
  }
  function setLinkTension(value) {
    config.link_tension = value;
    force.linkStrength(value);
    reheatIfForceActive();
  }

  function wirePhysicsSlider(sliderId, valueId, onChange) {
    var slider = document.getElementById(sliderId);
    var valueLabel = document.getElementById(valueId);
    if (!slider) return;
    slider.addEventListener('input', function() {
      var v = parseFloat(this.value);
      if (valueLabel) valueLabel.textContent = v;
      onChange(v);
    });
  }
  wirePhysicsSlider('chargeSlider', 'chargeValue', setCharge);
  wirePhysicsSlider('collisionSlider', 'collisionValue', setCollision);
  wirePhysicsSlider('linkTensionSlider', 'linkTensionValue', setLinkTension);

  // ---- Edge Width multiplier slider ----
  function setEdgeWidthMult(value) {
    edgeWidthMult = value;
    // Cheap visual-only update; no need to reheat the simulation.
    applyVisualScaleMultipliers();
  }
  wirePhysicsSlider('edgeWidthMultSlider', 'edgeWidthMultValue', setEdgeWidthMult);

  // ---- Node Size multiplier slider ----
  function setNodeSizeMult(value) {
    nodeSizeMult = value;
    // Invalidate cached quadtree so collision detection uses updated radii.
    _collideTickId = -1;
    applyVisualScaleMultipliers();
  }
  wirePhysicsSlider('nodeSizeMultSlider', 'nodeSizeMultValue', setNodeSizeMult);

  // ---- Click-glow strength slider (0 = off) ----
  function setGlowStrength(value) {
    glowStrength = value;
    // Re-apply highlight styling so an active click-glow updates live.
    if (highlightedNodeIndex !== null) {
      applyNeighborHighlightStyling();
    } else if (useCanvasEdges) {
      drawCanvasEdges();
    }
  }
  wirePhysicsSlider('glowStrengthSlider', 'glowStrengthValue', setGlowStrength);

  var physicsResetBtn = document.getElementById('physicsResetButton');
  if (physicsResetBtn) {
    physicsResetBtn.addEventListener('click', function() {
      setCharge(DEFAULT_CHARGE);
      setCollision(DEFAULT_COLLISION);
      setLinkTension(DEFAULT_LINK_TENSION);
      setEdgeWidthMult(1.0);
      setNodeSizeMult(1.0);
      setGlowStrength(1.0);

      var chargeSlider    = document.getElementById('chargeSlider');
      var collisionSlider = document.getElementById('collisionSlider');
      var tensionSlider   = document.getElementById('linkTensionSlider');
      var ewSlider        = document.getElementById('edgeWidthMultSlider');
      var nsSlider        = document.getElementById('nodeSizeMultSlider');
      var glowSlider      = document.getElementById('glowStrengthSlider');
      if (chargeSlider)    chargeSlider.value    = DEFAULT_CHARGE;
      if (collisionSlider) collisionSlider.value = DEFAULT_COLLISION;
      if (tensionSlider)   tensionSlider.value   = DEFAULT_LINK_TENSION;
      if (ewSlider)        ewSlider.value        = 1.0;
      if (nsSlider)        nsSlider.value        = 1.0;
      if (glowSlider)      glowSlider.value      = 1.0;

      var chargeVal    = document.getElementById('chargeValue');
      var collisionVal = document.getElementById('collisionValue');
      var tensionVal   = document.getElementById('linkTensionValue');
      var ewVal        = document.getElementById('edgeWidthMultValue');
      var nsVal        = document.getElementById('nodeSizeMultValue');
      var glowVal      = document.getElementById('glowStrengthValue');
      if (chargeVal)    chargeVal.textContent    = DEFAULT_CHARGE;
      if (collisionVal) collisionVal.textContent = DEFAULT_COLLISION;
      if (tensionVal)   tensionVal.textContent   = DEFAULT_LINK_TENSION;
      if (ewVal)        ewVal.textContent        = '1';
      if (nsVal)        nsVal.textContent        = '1';
      if (glowVal)      glowVal.textContent      = '1';
    });
  }

  // ---- DENSITY PANEL (grid size / blur / opacity sliders) ----
  // Snapshot the values the graph was generated with, so Reset restores
  // exactly those, not a hardcoded JS default.
  var DEFAULT_DENSITY_GRID_SIZE = densityGridSize;
  var DEFAULT_DENSITY_BLUR = densityBlur;
  var DEFAULT_DENSITY_OPACITY = densityOpacity;

  // Only visually matters while the density layer is toggled on, but the
  // values are stored either way (so turning the layer on later reflects
  // whatever the sliders were last set to).
  function setDensityGridSize(value) {
    densityGridSize = value;
    if (densityVisible) drawDensityLayer();
  }
  function setDensityBlur(value) {
    densityBlur = value;
    if (densityVisible) drawDensityLayer();
  }
  function setDensityOpacity(value) {
    densityOpacity = value;
    if (densityVisible) drawDensityLayer();
  }
  wirePhysicsSlider('densityGridSizeSlider', 'densityGridSizeValue', setDensityGridSize);
  wirePhysicsSlider('densityBlurSlider', 'densityBlurValue', setDensityBlur);
  wirePhysicsSlider('densityOpacitySlider', 'densityOpacityValue', setDensityOpacity);

  var densityResetBtn = document.getElementById('densityResetButton');
  if (densityResetBtn) {
    densityResetBtn.addEventListener('click', function() {
      setDensityGridSize(DEFAULT_DENSITY_GRID_SIZE);
      setDensityBlur(DEFAULT_DENSITY_BLUR);
      setDensityOpacity(DEFAULT_DENSITY_OPACITY);

      var gridSlider = document.getElementById('densityGridSizeSlider');
      var blurSlider = document.getElementById('densityBlurSlider');
      var opacitySlider = document.getElementById('densityOpacitySlider');
      if (gridSlider) gridSlider.value = DEFAULT_DENSITY_GRID_SIZE;
      if (blurSlider) blurSlider.value = DEFAULT_DENSITY_BLUR;
      if (opacitySlider) opacitySlider.value = DEFAULT_DENSITY_OPACITY;

      var gridVal = document.getElementById('densityGridSizeValue');
      var blurVal = document.getElementById('densityBlurValue');
      var opacityVal = document.getElementById('densityOpacityValue');
      if (gridVal) gridVal.textContent = DEFAULT_DENSITY_GRID_SIZE;
      if (blurVal) blurVal.textContent = DEFAULT_DENSITY_BLUR;
      if (opacityVal) opacityVal.textContent = DEFAULT_DENSITY_OPACITY;
    });
  }

  // Exports the currently filtered nodes/edges (respecting the weight and
  // component sliders — whatever's "in scope" right now, not necessarily
  // what's on screen if edges are toggled off) together with their
  // precomputed stats, as a single JSON file.
  var exportDataBtn = document.getElementById('exportDataButton');
  if (exportDataBtn) {
    exportDataBtn.addEventListener('click', function() {
      var nodesOut = graph.nodes.map(function(d) {
        return {
          id: d.index,
          name: d.node_name,
          pagerank: d.node_pagerank,
          hits_hub: d.node_hits_hub,
          hits_authority: d.node_hits_authority,
          degree_centrality: d.node_degree_centrality,
          closeness_centrality: d.node_closeness_centrality,
          betweenness_centrality: d.node_betweenness_centrality
        };
      });
      var edgesOut = graph.links.map(function(d) {
        return {
          source: (d.source && d.source.node_name !== undefined) ? d.source.node_name : d.source,
          target: (d.target && d.target.node_name !== undefined) ? d.target.node_name : d.target,
          weight: d.edge_weight
        };
      });
      var payload = { nodes: nodesOut, edges: edgesOut };
      var blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url;
      a.download = '{{ title }}_export.json';
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  // =========================================================================
  // NODE SELECTION (input for statistical enrichment)
  // Select mode: drag = marquee (replaces selection), Shift+drag = add,
  // click a node = toggle it, click empty space / Esc / chip = clear.
  // While active, node-drag, pan and the click-highlight are suppressed by
  // capture-phase listeners on the container (they run before d3's own
  // handlers on the svg/nodes). Wheel zoom still works. Mouse only (no touch).
  // The selection is keyed by node .index, which never changes, so it survives
  // edge-threshold changes.
  // =========================================================================
  var selectMode = false;
  var selectedIndices = new Set();
  var isSelecting = false, didSelectDrag = false, selectStart = null;
  var selectModeBtn = document.getElementById('selectModeBtn');
  var selectionCountEl = document.getElementById('selectionCount');
  var containerEl = container.node();
  var selectRect = container.append('div').attr('class', 'selection-rect').style('display', 'none');

  function containerPoint(e) {
    var r = containerEl.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }
  function nodeScreenPos(d) {
    return { x: d.x * currentTransform.scale + currentTransform.translate[0],
             y: d.y * currentTransform.scale + currentTransform.translate[1] };
  }
  function nodeAtPoint(p) {
    var best = null, bestDist = Infinity;
    graph.nodes.forEach(function(d) {
      var sp = nodeScreenPos(d);
      var dist = Math.sqrt((sp.x - p.x) * (sp.x - p.x) + (sp.y - p.y) * (sp.y - p.y));
      var r = Math.max(6, (parseFloat(d.node_size) || 8) * nodeSizeMult * currentTransform.scale);
      if (dist <= r && dist < bestDist) { best = d; bestDist = dist; }
    });
    return best;
  }

  function updateSelectionUI() {
    node.classed('node-selected', function(d) { return selectedIndices.has(d.index); });
    if (selectionCountEl) {
      var n = selectedIndices.size;
      selectionCountEl.style.display = n > 0 ? '' : 'none';
      selectionCountEl.textContent = n + ' selected \u2715';
      selectionCountEl.title = 'Click to clear selection';
    }
    var assocBtn = document.getElementById('assocButton');
    if (assocBtn) {
      assocBtn.disabled = (selectedIndices.size === 0);
      assocBtn.title = assocBtn.disabled ? 'Select nodes first' : 'Test the selected nodes for enriched properties';
    }
  }
  function setSelection(next) {
    selectedIndices = next;
    updateSelectionUI();
  }
  function setSelectMode(on) {
    selectMode = on;
    container.classed('select-mode', on);
    if (selectModeBtn) {
      selectModeBtn.classList.toggle('active', on);
      selectModeBtn.textContent = on ? 'Select: On' : 'Select';
    }
    if (!on) { isSelecting = false; selectRect.style('display', 'none'); }
  }

  containerEl.addEventListener('mousedown', function(e) {
    if (!selectMode || e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    var p = containerPoint(e);
    isSelecting = true;
    didSelectDrag = false;
    selectStart = { x: p.x, y: p.y, add: !!e.shiftKey };
  }, true);

  window.addEventListener('mousemove', function(e) {
    if (!isSelecting) return;
    var p = containerPoint(e);
    if (Math.abs(p.x - selectStart.x) > 2 || Math.abs(p.y - selectStart.y) > 2) didSelectDrag = true;
    if (!didSelectDrag) return;
    selectRect.style('display', 'block')
      .style('left', Math.min(selectStart.x, p.x) + 'px')
      .style('top', Math.min(selectStart.y, p.y) + 'px')
      .style('width', Math.abs(p.x - selectStart.x) + 'px')
      .style('height', Math.abs(p.y - selectStart.y) + 'px');
  });

  window.addEventListener('mouseup', function(e) {
    if (!isSelecting) return;
    isSelecting = false;
    selectRect.style('display', 'none');
    if (!didSelectDrag) return; // plain click: handled by the click listener below
    var p = containerPoint(e);
    var x0 = Math.min(selectStart.x, p.x), x1 = Math.max(selectStart.x, p.x);
    var y0 = Math.min(selectStart.y, p.y), y1 = Math.max(selectStart.y, p.y);
    var next = selectStart.add ? new Set(selectedIndices) : new Set();
    graph.nodes.forEach(function(d) {
      var sp = nodeScreenPos(d);
      if (sp.x >= x0 && sp.x <= x1 && sp.y >= y0 && sp.y <= y1) next.add(d.index);
    });
    setSelection(next);
  });

  containerEl.addEventListener('click', function(e) {
    if (!selectMode) return;
    e.stopPropagation(); // keep nodeClickHandler / background-clear from firing
    if (didSelectDrag) { didSelectDrag = false; return; } // click that ends a marquee drag
    var d = nodeAtPoint(containerPoint(e));
    if (d) {
      var next = new Set(selectedIndices);
      if (next.has(d.index)) next.delete(d.index); else next.add(d.index);
      setSelection(next);
    } else {
      setSelection(new Set());
    }
  }, true);

  if (selectModeBtn) selectModeBtn.addEventListener('click', function() { setSelectMode(!selectMode); });
  if (selectionCountEl) selectionCountEl.addEventListener('click', function() { setSelection(new Set()); });
  window.addEventListener('keydown', function(e) {
    if (e.key === 'Escape' && selectedIndices.size &&
        !(e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA'))) {
      setSelection(new Set());
    }
  });

  // =========================================================================
  // VARIABLES PANEL (which node properties are tested for enrichment)
  // enrichVarState[name] = { enabled: bool, dtypeOverride: 'num' | 'cat' }.
  // Defaults come from the intended dtype of each column (nodeColumnSpecs),
  // not from auto-detection, which misreads small graphs.
  // =========================================================================
  var enrichVarState = {};

  function populateEnrichVarList() {
    var container = document.getElementById('enrichVarList');
    if (!container) return;
    var specs = nodeColumnSpecs().filter(function(spec) {
      return spec.cheap ? hasVariation(spec.values()) : true;
    });
    if (!specs.length) {
      container.innerHTML = '<div class="node-info-placeholder">No variables available.</div>';
      return;
    }
    specs.forEach(function(spec) {
      if (!enrichVarState[spec.name]) enrichVarState[spec.name] = { enabled: true, dtypeOverride: spec.dtype };
    });
    container.innerHTML = specs.map(function(spec) {
      var st = enrichVarState[spec.name];
      var name = escapeHtml(spec.name);
      return '<div class="enrich-var-row dtype-' + st.dtypeOverride + (st.enabled ? '' : ' disabled') + '" data-key="' + name + '">' +
        '<label class="enrich-var-check"><input type="checkbox" class="enrich-var-checkbox" data-key="' + name + '"' + (st.enabled ? ' checked' : '') + '>' +
        '<span class="enrich-var-dot" aria-hidden="true"></span>' + name + '</label>' +
        '<select class="enrich-var-dtype" data-key="' + name + '">' +
          '<option value="num"' + (st.dtypeOverride === 'num' ? ' selected' : '') + '>Numeric</option>' +
          '<option value="cat"' + (st.dtypeOverride === 'cat' ? ' selected' : '') + '>Category</option>' +
        '</select></div>';
    }).join('');

    // Names are escaped in the markup; read the real key back from the spec list.
    var keyByEscaped = {};
    specs.forEach(function(spec) { keyByEscaped[escapeHtml(spec.name)] = spec.name; });
    container.querySelectorAll('.enrich-var-checkbox').forEach(function(cb) {
      cb.addEventListener('change', function() {
        var key = keyByEscaped[cb.getAttribute('data-key')];
        enrichVarState[key].enabled = cb.checked;
        cb.closest('.enrich-var-row').classList.toggle('disabled', !cb.checked);
      });
    });
    container.querySelectorAll('.enrich-var-dtype').forEach(function(sel) {
      sel.addEventListener('change', function() {
        var key = keyByEscaped[sel.getAttribute('data-key')];
        enrichVarState[key].dtypeOverride = sel.value;
        var row = sel.closest('.enrich-var-row');
        row.classList.remove('dtype-num', 'dtype-cat');
        row.classList.add('dtype-' + sel.value);
      });
    });
    if (typeof positionSidePanels === 'function') positionSidePanels();
  }
  populateEnrichVarList();

  // =========================================================================
  // ENRICHMENT: test which node properties are over-represented / shifted in
  // the selected nodes (engine: associations.js -> D3BlocksAssociations).
  // =========================================================================
  function runSelectionEnrichment() {
    var names = Object.keys(enrichVarState).filter(function(k) { return enrichVarState[k].enabled; });
    // Only the checked variables are built, so unchecked statistics are never computed.
    var columns = buildNodeColumns(names);
    var dtypeOverrides = {};
    Object.keys(columns).forEach(function(k) { dtypeOverrides[k] = enrichVarState[k].dtypeOverride; });
    var yBits = graph.nodes.map(function(d) { return selectedIndices.has(d.index) ? 1 : 0; });

    var alphaInput = document.getElementById('enrichAlphaInput');
    var alpha = alphaInput ? parseFloat(alphaInput.value) : 0.05;
    if (!isFinite(alpha) || alpha <= 0 || alpha > 1) alpha = 0.05;
    var multSelect = document.getElementById('enrichMultTestSelect');
    var multtest = multSelect ? multSelect.value : 'holm';

    return {
      results: D3BlocksAssociations.enrichment(columns, yBits, alpha, dtypeOverrides, multtest),
      nCols: Object.keys(columns).length,
      nSelected: selectedIndices.size,
      nTotal: graph.nodes.length,
      alpha: alpha,
      multtest: multtest
    };
  }

  function formatPValue(p) {
    if (p === 0) return '<1e-300';
    if (p < 0.0001) return p.toExponential(2);
    return p.toFixed(4);
  }

  var assocPanelEl = document.getElementById('assocPanel');
  function showAssociationsPanel() {
    if (!assocPanelEl || !window.D3BlocksAssociations) return;
    var AS = window.D3BlocksAssociations;
    var res = runSelectionEnrichment();
    document.getElementById('assocPanelTitle').textContent = 'Associations for selection';
    document.getElementById('assocPanelSub').textContent =
      res.nSelected + ' of ' + res.nTotal + ' nodes selected \u2014 ' + res.results.length +
      ' significant of ' + res.nCols + ' properties tested (\u03b1=' + res.alpha + ', ' +
      (res.multtest === 'bonferroni' ? 'Bonferroni' : 'Holm') + '-corrected)';

    var body = document.getElementById('assocPanelBody');
    if (res.nCols === 0) {
      body.innerHTML = '<div class="node-info-placeholder">No variables to test. Check at least one in the Variables panel.</div>';
    } else if (res.results.length === 0) {
      body.innerHTML = '<div class="node-info-placeholder">No statistically significant associations found for this selection.</div>';
    } else {
      var html = '<div class="assoc-table">';
      html += '<div class="assoc-th num">P</div><div class="assoc-th num">P (adj)</div><div class="assoc-th">Property</div><div class="assoc-th">Value</div><div class="assoc-th">Effect</div>';
      res.results.forEach(function(r) {
        var effect;
        if (r.dtype === 'num') {
          var sel = r.sel || {}, rest = r.rest || {};
          effect = (r.zscore > 0 ? 'significantly higher' : 'significantly lower') +
            ' \u2014 sel mean ' + AS.formatStatNum(sel.mean) + ', std ' + AS.formatStatNum(sel.std) +
            ', med ' + AS.formatStatNum(sel.median) +
            ' \u00b7 rest mean ' + AS.formatStatNum(rest.mean) + ', med ' + AS.formatStatNum(rest.median);
        } else {
          effect = r.overlap_X + ' of ' + r.samplesize_N + ' selected have it (' + r.nr_succes_pop_n + ' total in network)';
        }
        html += '<div class="assoc-td num">' + formatPValue(r.P) + '</div>' +
                '<div class="assoc-td num">' + formatPValue(r.Padj) + '</div>' +
                '<div class="assoc-td">' + escapeHtml(r.category_name) + '</div>' +
                '<div class="assoc-td">' + escapeHtml(r.dtype === 'num' ? 'numeric' : r.value) + '</div>' +
                '<div class="assoc-td">' + escapeHtml(effect) + '</div>';
      });
      html += '</div>';
      body.innerHTML = html;
    }
    body.insertAdjacentHTML('beforeend',
      '<div class="assoc-note">Network statistics are computed on the edges currently shown (edge threshold).</div>');
    assocPanelEl.classList.add('open');
    if (typeof positionSidePanels === 'function') positionSidePanels();
  }

  var assocBtnEl = document.getElementById('assocButton');
  if (assocBtnEl) assocBtnEl.addEventListener('click', function() {
    if (selectedIndices.size === 0) return;
    showAssociationsPanel();
  });
  var assocCloseEl = document.getElementById('assocPanelClose');
  if (assocCloseEl) assocCloseEl.addEventListener('click', function() { assocPanelEl.classList.remove('open'); });

  // Drag the top handle to resize the panel (bottom-anchored: dragging up = taller).
  (function setupAssocPanelResize() {
    var handle = document.getElementById('assocPanelResizeHandle');
    if (!handle || !assocPanelEl) return;
    var startY = 0, startH = 0;
    function onMove(e) {
      var maxH = Math.floor(window.innerHeight * 0.85);
      assocPanelEl.style.height = Math.max(120, Math.min(maxH, startH + (startY - e.clientY))) + 'px';
    }
    function onUp() {
      handle.classList.remove('dragging');
      document.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseup', onUp);
    }
    handle.addEventListener('mousedown', function(e) {
      e.preventDefault();
      startY = e.clientY;
      startH = assocPanelEl.getBoundingClientRect().height;
      handle.classList.add('dragging');
      document.addEventListener('mousemove', onMove);
      document.addEventListener('mouseup', onUp);
    });
  })();

  //Restart the visualisation after any node and link changes
  function restart() {
    // Network statistics in the results were computed on the previous edge set.
    if (assocPanelEl) assocPanelEl.classList.remove('open');

    renderLinks();

    node = node.data(graph.nodes);
    node.enter().insert("circle", ".cursor").attr("class", "node").attr("r", 5).call(force.drag);

    if (currentLayout === 'force') {
      tickCount = 0;
      force.start();
    } else {
      // Static layout active: re-apply it (new/changed nodes need positions
      // too) instead of reheating the physics simulation.
      if (currentLayout === 'circular') layoutCircular();
      else if (currentLayout === 'grid') layoutGrid();
      updatePositions();
    }
    // The edge set just changed (slider), so any active click-highlight (and
    // the connections list in the Node Info panel) may reference edges that
    // no longer exist — clear both rather than risk something stale.
    highlightedNodeIndex = null;
    nodeInfoHistory = [];
    nodeInfoHistoryPos = -1;
    applyStatStyling();
    applyNeighborHighlightStyling(); // resets node (g) opacity — renderStatStyling() never touches it
    renderNodeInfoPlaceholder();
    updateNodeInfoNavButtons();
  }

    function resizeGraph() {
    
        if (config.width === window.innerWidth) {
            width = window.innerWidth;
        }
    
        if (config.height === null) {
            var header = document.querySelector(".header-row");
            var headerHeight = header ? header.offsetHeight : 0;
            height = window.innerHeight - headerHeight;
        }
    
        container
            .style("width", width + "px")
            .style("height", height + "px");
    
        container.select("svg")
            .attr("width", width)
            .attr("height", height);
    
        canvasEl.width = width;
        canvasEl.height = height;
    
        densityCanvasEl.width = width;
        densityCanvasEl.height = height;
    
        force.size([width, height]).resume();
    
        drawCanvasEdges();
        drawDensityLayer();
    }
    
    window.addEventListener("resize", resizeGraph);

  // =========================================================================
  // SEARCH
  // Matches node_name (label) and name (id) fields.  Results are ranked:
  // prefix matches first, then substring; ties broken by shorter name.
  // Selecting a result highlights the node with a yellow ring AND selects it
  // into the Node Info panel (same as clicking it directly).
  // =========================================================================
  var searchInputEl   = document.getElementById('searchInput');
  var searchResultsEl = document.getElementById('searchResults');
  if (searchInputEl && searchResultsEl) {
    var _searchActiveIdx = -1;
    var _searchMatches   = []; // array of node datum objects

    function _clearSearchHighlight() {
      searchHighlightedIndex = null;
      node.classed('search-hit', false);
    }

    function _highlightSearchNode(datum) {
      searchHighlightedIndex = datum.index;
      node.classed('search-hit', function(d) { return d.index === datum.index; });
    }

    function _jumpToNode(datum) {
      // 1. Highlight ring
      _highlightSearchNode(datum);

      // 2. Pan the SVG so the node is centred in the viewport at the current scale.
      var s  = currentTransform.scale  || 1;
      var cx = (width  || window.innerWidth)  / 2;
      var cy = (height || window.innerHeight) / 2;
      var tx = cx - datum.x * s;
      var ty = cy - datum.y * s;

      // KEY FIX: tell the zoom behaviour about the new translate/scale BEFORE
      // the transition fires.  Without this, the next user scroll/drag fires
      // the zoom handler with the behaviour's stale internal state, snapping
      // the view back to wherever it was before the jump.
      if (zoomBehavior) {
        zoomBehavior.translate([tx, ty]).scale(s);
      }
      currentTransform.scale     = s;
      currentTransform.translate = [tx, ty];

      // Animate the SVG <g> to the new position.
      var svgG = d3.select(svg.node().parentNode).select('svg g');
      svg.transition().duration(500)
        .attr('transform', 'translate(' + tx + ',' + ty + ') scale(' + s + ')')
        .each('end', function() {
          // Redraw canvas overlays at the final position once animation settles.
          drawCanvasEdges();
          drawDensityLayer();
        });
      svg.classed('labels-hidden', s < labelZoomThreshold);
      // Immediate redraw for canvas edges (they stay correct during animation
      // because currentTransform is already updated above).
      drawCanvasEdges();

      // 3. Select the node into the click-highlight / Node Info panel —
      //    identical to the user clicking it directly.
      if (highlightedNodeIndex !== datum.index) {
        navigateNodeInfo(datum, null, false);
      }

      // 4. Close dropdown
      searchResultsEl.classList.remove('open');
      searchInputEl.value  = datum.node_name || datum.name || '';
      searchInputEl.blur();
    }

    function _renderSearchResults(query) {
      var q = query.trim().toLowerCase();
      _searchActiveIdx = -1;
      if (!q) {
        _searchMatches = [];
        searchResultsEl.innerHTML = '';
        searchResultsEl.classList.remove('open');
        return;
      }

      // Build candidate list from live graph.nodes (respects current slider state)
      var all = graph.nodes;
      _searchMatches = all.filter(function(d) {
        var label = (d.node_name || d.name || '').toLowerCase();
        return label.indexOf(q) !== -1;
      }).sort(function(a, b) {
        var al = (a.node_name || a.name || '').toLowerCase();
        var bl = (b.node_name || b.name || '').toLowerCase();
        var ap = al.indexOf(q) === 0 ? 0 : 1;
        var bp = bl.indexOf(q) === 0 ? 0 : 1;
        if (ap !== bp) return ap - bp;
        return al.length - bl.length || al.localeCompare(bl);
      }).slice(0, 12);

      if (!_searchMatches.length) {
        searchResultsEl.innerHTML = '<div class="search-item" style="opacity:0.5;cursor:default">No matches</div>';
        searchResultsEl.classList.add('open');
        return;
      }
      searchResultsEl.innerHTML = _searchMatches.map(function(d, i) {
        var label = d.node_name || d.name || ('Node ' + d.index);
        var meta  = 'idx ' + d.index;
        if (d.group !== undefined && d.group !== null && String(d.group) !== '-1' && String(d.group) !== '') {
          meta += ' · g' + d.group;
        }
        return '<div class="search-item" data-idx="' + i + '">' +
               escapeHtml(label) +
               '<div class="meta">' + escapeHtml(meta) + '</div></div>';
      }).join('');
      searchResultsEl.classList.add('open');
    }

    searchInputEl.addEventListener('input', function() {
      _renderSearchResults(searchInputEl.value);
    });
    searchInputEl.addEventListener('focus', function() {
      if (searchInputEl.value.trim()) _renderSearchResults(searchInputEl.value);
    });
    searchInputEl.addEventListener('keydown', function(e) {
      var open = searchResultsEl.classList.contains('open') && _searchMatches.length;
      if (!open) {
        if (e.key === 'Enter' && searchInputEl.value.trim()) {
          if (_searchMatches.length) _jumpToNode(_searchMatches[0]);
        }
        return;
      }
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        _searchActiveIdx = Math.min(_searchMatches.length - 1, _searchActiveIdx + 1);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        _searchActiveIdx = Math.max(0, _searchActiveIdx - 1);
      } else if (e.key === 'Enter') {
        e.preventDefault();
        var d = _searchMatches[_searchActiveIdx >= 0 ? _searchActiveIdx : 0];
        if (d) _jumpToNode(d);
        return;
      } else if (e.key === 'Escape') {
        searchResultsEl.classList.remove('open');
        searchInputEl.blur();
        return;
      } else { return; }

      // Highlight active item
      searchResultsEl.querySelectorAll('.search-item').forEach(function(el, i) {
        el.classList.toggle('active', i === _searchActiveIdx);
        if (i === _searchActiveIdx) el.scrollIntoView({ block: 'nearest' });
      });
    });

    searchResultsEl.addEventListener('mousedown', function(e) {
      // mousedown fires before blur so the list stays open long enough to register
      var item = e.target.closest('.search-item');
      if (!item) return;
      e.preventDefault();
      var idx = parseInt(item.getAttribute('data-idx'), 10);
      if (!isNaN(idx) && _searchMatches[idx]) _jumpToNode(_searchMatches[idx]);
    });

    // Close dropdown when clicking outside
    document.addEventListener('click', function(e) {
      if (!e.target.closest('.search-wrap')) searchResultsEl.classList.remove('open');
    });

    // Clear search highlight when the user clicks empty background
    var _origBgClick = container.on('click');
    container.on('click', function() {
      if (panOrZoomOccurred) { panOrZoomOccurred = false; return; }
      _clearSearchHighlight();
      clearNeighborHighlight();
    });
  } // end search block

}