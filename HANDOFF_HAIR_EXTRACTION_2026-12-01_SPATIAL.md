# Frontier Chronicles — Hair Extraction
# Spatial Mask Cleanup Handoff
Date: 2026-12-01

## 1. Current Objective

Remove false-positive face regions using the hair core as reference,
while preserving flyaway hairs and thin hair strands.

Spatial Mask Cleanup is experimental.
No production cleanup method has been approved.

## 2. Repository State

Repository: ~/hair-extraction/face-parsing
Branch: main

Last verified synchronized baseline:
5ab60a7794ecf934f57d281548fc02063a4da556

Remote baseline at that verification:
5ab60a7794ecf934f57d281548fc02063a4da556

Recheck local/remote synchronization and working tree
at the beginning of the next session.

## 3. Preprocessing Baseline

Two methods remain under comparison:

- direct_resize
- mean_letterbox

Source image:
FC_Hair_Klein_Reference_001.png

Original probability alpha conversion uses smoothstep.

Existing outputs:
~/hair-extraction/outputs/alpha_conversion_001/

Do not overwrite original probability maps.

## 4. Spatial Cleanup Experiments

### Convex Hull Spatial Cleanup

Output:
outputs/spatial_cleanup_001/

Results:

Direct Resize:
- Core pixels: 80,071
- Hull pixels: 171,637
- Hull/Core ratio: 2.144

Mean Letterbox:
- Core pixels: 78,384
- Hull pixels: 159,729
- Hull/Core ratio: 2.038

Both variants preserved all core pixels.

However, actual changed-region visual inspection
showed excessive forehead removal and eye-area contamination.

Decision:
Do not adopt Convex Hull cleanup.

### Local Hairline Boundary

Output:
outputs/local_hairline_001/

The estimated boundary follows the central hairline
more closely than the convex hull approach.

However, thin strands extending below the hairline
must be protected.

### Hairline-aware Connected Component Cleanup

Output:
outputs/hairline_classification_001/

Core threshold: 192
Candidate threshold: 64

Direct Resize:
- Candidate pixels: 1,794
- Components: 1
- Protected: 0
- Removal candidates: 0
- Uncertain: 1,794

Mean Letterbox:
- Candidate pixels: 1,822
- Components: 2
- Protected: 0
- Removal candidates: 0
- Uncertain: 1,822

Decision:
Component-level classification is insufficient.
Different semantic regions are mixed within one component.

### Local Thickness Analysis

Output:
outputs/local_thickness_001/

Compared distance-transform radius thresholds:
2px and 4px.

Visual inspection:
- Thin strand-like regions near the central hairline are detected.
- Differences between 2px and 4px are visually limited.
- Broad forehead false positives are not sufficiently classified.
- No alpha maps were modified.

Decision:
Retain as an experimental feature.
Do not adopt as a production cleanup method.

## 5. Current Technical Conclusions

1. Core preservation is mandatory.
2. Convex hull geometry is unsuitable for this hairstyle.
3. Hairline position is useful spatial information.
4. Connected-component-level classification is too coarse.
5. Local thickness alone is insufficient.
6. Flyaway hairs and thin strands require explicit protection.
7. No destructive alpha modification has been approved.

## 6. Next Recommended Work

Continue Spatial Mask Cleanup.

Recommended next experiment:

Combine:
- hairline-relative position
- local thickness
- probability confidence
- distance from core
- strand connectivity

Expand the candidate region carefully so that
forehead false positives can be evaluated without
including the eyes or unrelated facial regions.

Use three diagnostic categories:
- Protected
- Removal candidate
- Uncertain

Do not apply alpha modification until visual evaluation
and quantitative validation are satisfactory.

Compare direct_resize and mean_letterbox throughout.

## 7. Pending Work

After Spatial Mask Cleanup is validated:

Proceed to Color Decontamination.

Color Decontamination must be treated as a separate
stage from alpha-mask correction.

## 8. Preservation Rules

- Preserve original probability maps.
- Preserve existing experimental outputs.
- Do not overwrite previous validation results.
- Do not adopt experimental methods without visual validation.
- Keep all changes reproducible through scripts.
