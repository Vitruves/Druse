// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include <simd/simd.h>
#import "ShaderTypes.h"

using namespace metal;

// Function constant for Z-slab clipping in triangle-mesh fragment shaders.
// Compiling a clipping-off variant removes `discard_fragment()` completely,
// restoring full Apple Silicon TBDR Hidden Surface Removal (HSR).
constant bool kEnableClipping [[function_constant(0)]];

inline float viewZToDepth(float viewZ, constant Uniforms &uniforms) {
    // Standard perspective/ortho projection: P[0][2]=P[1][2]=P[0][3]=P[1][3]=0.
    float clipZ = uniforms.projectionMatrix[2][2] * viewZ + uniforms.projectionMatrix[3][2];
    float clipW = uniforms.projectionMatrix[2][3] * viewZ + uniforms.projectionMatrix[3][3];
    return clipZ / clipW;
}

// ============================================================================
// MARK: - Background Gradient
// ============================================================================

struct BackgroundVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

vertex BackgroundVertexOut backgroundVertex(uint vertexID [[vertex_id]]) {
    // Fullscreen triangle strip: 4 vertices covering clip space
    float2 positions[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    float2 texCoords[4] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 1.0)
    };

    BackgroundVertexOut out;
    out.position = float4(positions[vertexID], 0.9999, 1.0);
    out.texCoord = texCoords[vertexID];
    return out;
}

/// Background colour at `uv` (origin bottom-left). The background pass draws it, and the
/// ribbon fades in from it.
inline float3 backgroundColor(float2 uv, constant Uniforms &uniforms) {
    float3 bottomColor, topColor, plainColor;
    if (uniforms.themeMode == 1) {
        // Light theme
        bottomColor = float3(0.94, 0.94, 0.96);
        topColor    = float3(0.99, 0.99, 1.00);
        plainColor  = float3(1.0, 1.0, 1.0);
    } else {
        // Dark theme
        bottomColor = float3(0.06, 0.07, 0.10);
        topColor    = float3(0.14, 0.16, 0.22);
        plainColor  = float3(0.0, 0.0, 0.0);
    }
    float2 center = uv - float2(0.5);
    float vignetteStrength = uniforms.themeMode == 1 ? 0.08 : 0.3;
    float vignette = 1.0 - vignetteStrength * dot(center, center);
    float3 gradient = mix(bottomColor, topColor, uv.y) * vignette;
    // Blend between plain color and gradient based on backgroundOpacity
    return mix(plainColor, gradient, uniforms.backgroundOpacity);
}

fragment float4 backgroundFragment(BackgroundVertexOut in [[stage_in]],
                                   constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]) {
    return float4(backgroundColor(in.texCoord, uniforms), 1.0);
}

/// Background colour behind a fragment, from its window position.
inline float3 backgroundColorBehind(float4 fragCoord, constant Uniforms &uniforms) {
    float2 uv = fragCoord.xy / uniforms.viewportSize;
    return backgroundColor(float2(uv.x, 1.0 - uv.y), uniforms);
}

/// Depth cueing: dims a lit colour as `viewDepth` (distance into the screen) grows past the
/// view centre, so the far side of the scene recedes. It only scales the brightness: far atoms
/// keep their hue and stay opaque, they never wash out into the background.
inline float3 depthCue(float3 color, float viewDepth, constant Uniforms &uniforms) {
    float amount = saturate((viewDepth - uniforms.depthCueStart) * uniforms.depthCueInvSpan)
                 * uniforms.depthCueStrength;
    return color * (1.0 - amount);
}

// Highlight of the selected atom and of selected residues.
constant float3 kSelectedAtomColor = float3(1.0, 0.95, 0.3);
constant float3 kSelectedResidueColor = float3(0.0, 0.9, 0.9);

// ============================================================================
// MARK: - Atom Impostor Sphere
// ============================================================================

struct AtomVertexOut {
    float4 position [[position]];
    float3 viewCenter;      // sphere center in view space
    float  radius;
    float4 color;
    float2 quadCoord;       // [-1,1] billboard coordinates
    int    atomIndex;
    int    flags;
    float  expandedRadius;
    int    formalCharge;
};

struct AtomFragmentOut {
    float4 color [[color(0)]];
    float  depth [[depth(any)]];
};

vertex AtomVertexOut atomVertex(
    uint vertexID   [[vertex_id]],
    uint instanceID [[instance_id]],
    constant AtomInstance *instances [[buffer(BufferIndexInstances)]],
    constant Uniforms     &uniforms [[buffer(BufferIndexUniforms)]]
) {
    AtomInstance inst = instances[instanceID];

    // Billboard quad corners (triangle strip: 4 vertices)
    float2 corners[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    float2 corner = corners[vertexID];

    // Transform sphere center to view space
    float4 worldPos = uniforms.modelMatrix * float4(inst.position, 1.0);
    float4 viewPos  = uniforms.viewMatrix * worldPos;
    float3 viewCenter = viewPos.xyz;

    // Tighter billboard expansion (ray-sphere in atomFragment uses exact radius `r`;
    // 1.08x preserves MSAA edge coverage while eliminating ~36% wasted fragments).
    float displayRadius = inst.radius;
    float expand = displayRadius * 1.08;

    AtomVertexOut out;
    // Early behind-camera, Z-slab, and conservative NDC frustum culling:
    // collapse off-screen quads to a single outside-clip vertex so 0 fragments execute.
    float viewZ = -viewCenter.z;
    bool culled = (viewZ + displayRadius <= 0.05);
    if (!culled && uniforms.enableClipping) {
        if (viewZ + displayRadius < uniforms.clipNearZ || viewZ - displayRadius > uniforms.clipFarZ) {
            culled = true;
        }
    }
    if (!culled) {
        float4 centerClip = uniforms.projectionMatrix * viewPos;
        if (centerClip.w > 0.0) {
            float p00 = uniforms.projectionMatrix[0][0];
            float p11 = uniforms.projectionMatrix[1][1];
            float rx = sqrt(p00 * p00 + 1.0) * expand;
            float ry = sqrt(p11 * p11 + 1.0) * expand;
            if (abs(centerClip.x) > centerClip.w + rx || abs(centerClip.y) > centerClip.w + ry) {
                culled = true;
            }
        }
    }
    if (culled) {
        out.position       = float4(2.0, 2.0, 2.0, 1.0);
        out.viewCenter     = viewCenter;
        out.radius         = displayRadius;
        out.color          = inst.color;
        out.quadCoord      = float2(0.0);
        out.atomIndex      = inst.atomIndex;
        out.flags          = inst.flags;
        out.expandedRadius = expand;
        out.formalCharge   = inst.formalCharge;
        return out;
    }

    // Offset in view space (camera-aligned billboard)
    float4 billboardPos = viewPos;
    billboardPos.xy += corner * expand;

    out.position       = uniforms.projectionMatrix * billboardPos;
    out.viewCenter     = viewCenter;
    out.radius         = displayRadius;
    out.color          = inst.color;
    out.quadCoord      = corner;
    out.atomIndex      = inst.atomIndex;
    out.flags          = inst.flags;
    out.expandedRadius = expand;
    out.formalCharge   = inst.formalCharge;
    return out;
}

fragment AtomFragmentOut atomFragment(
    AtomVertexOut in [[stage_in]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    // Ray-sphere intersection in view space (orthographic ray along -Z from billboard plane).
    // Since billboard lies at viewCenter.z, oc = (xy, 0), b = 0, disc = r^2 - |xy|^2.
    float2 xy = in.quadCoord * in.expandedRadius;
    float r = in.radius;
    float disc = r * r - dot(xy, xy);

    if (disc < 0.0) {
        discard_fragment();
    }

    float dz = sqrt(disc);
    float hitZ = in.viewCenter.z + dz;
    if (hitZ >= -0.05) {
        discard_fragment();
    }

    // Z-slab clipping: discard fragments outside the slab range
    if (uniforms.enableClipping) {
        float viewZ = -hitZ;  // view space: -z is forward (into screen)
        if (viewZ < uniforms.clipNearZ || viewZ > uniforms.clipFarZ)
            discard_fragment();
    }

    // Exact unit normal without normalize() since |float3(xy, dz)| == r
    float3 normal = float3(xy, dz) * (1.0 / r);

    // Compute correct depth (2 FMAs + 1 div instead of 4x4 matrix multiply)
    float depth = viewZToDepth(hitZ, uniforms);
    if (depth < 0.0 || depth > 1.0) {
        discard_fragment();
    }

    float3 viewDir = float3(0.0, 0.0, 1.0); // camera looks along -z
    float3 baseColor = in.color.rgb;

    // Selection highlighting: a steady tint that the selection flash briefly intensifies.
    if (in.flags & 2) {
        baseColor = mix(baseColor, kSelectedResidueColor, 0.35 + 0.3 * uniforms.selectionFlash);
    }
    if (in.flags & 1) {
        baseColor = mix(baseColor, kSelectedAtomColor, 0.42 + 0.4 * uniforms.selectionFlash);
    }

    float3 litColor;
    float NdotV = max(normal.z, 0.0);
    if (uniforms.lightingMode == 0) {
        // Uniform lighting: high ambient + soft view-dependent shading
        litColor = baseColor * (0.60 + 0.40 * NdotV);
    } else {
        // Directional Blinn-Phong (uniforms.lightDirection is pre-transformed to view space)
        float3 lightDir = uniforms.lightDirection;
        float NdotL = max(dot(normal, lightDir), 0.0);
        float3 halfVec = normalize(lightDir + viewDir);
        float NdotH = max(dot(normal, halfVec), 0.0);
        float s2 = NdotH * NdotH;
        float s4 = s2 * s2;
        float s8 = s4 * s4;
        float s16 = s8 * s8;
        float s32 = s16 * s16;
        float specular = (s32 * s32) * 0.6;
        float omv = 1.0 - NdotV;
        float rim = (omv * omv * omv) * 0.15;
        litColor = baseColor * (uniforms.ambientIntensity + NdotL * uniforms.lightColor)
                 + specular * uniforms.lightColor
                 + rim * float3(0.4, 0.5, 0.7);
    }

    // Formal charge indicator: colored rim + symbol on sphere face
    if (in.formalCharge != 0) {
        // Fresnel rim glow — visible edge tint for charged atoms
        float rim2 = 1.0 - NdotV;
        float rimStrength = smoothstep(0.45, 0.85, rim2);
        float3 chargeColor = in.formalCharge > 0
            ? float3(0.3, 0.5, 1.0)   // blue for cation (+)
            : float3(1.0, 0.3, 0.2);  // red for anion (-)
        litColor = mix(litColor, chargeColor, rimStrength * 0.65);

        // +/- symbol rendered on the sphere face (screen-space on billboard)
        float2 symCenter = float2(0.0, -0.30);  // upper portion of sphere face
        float2 symPos = in.quadCoord - symCenter;
        float symScale = 0.18;
        float barThick = 0.06;

        bool symbolHit = false;
        // Horizontal bar (both + and -)
        bool hBar = abs(symPos.x) < symScale && abs(symPos.y) < barThick;
        if (in.formalCharge > 0) {
            // Vertical bar (+ only)
            bool vBar = abs(symPos.x) < barThick && abs(symPos.y) < symScale;
            symbolHit = hBar || vBar;
        } else {
            symbolHit = hBar;
        }

        // Only draw symbol where the sphere surface faces the camera (front hemisphere)
        if (symbolHit && NdotV > 0.3) {
            litColor = chargeColor;
        }
    }

    AtomFragmentOut out;
    out.color = float4(depthCue(litColor, -hitZ, uniforms), in.color.a);
    out.depth = depth;
    return out;
}

// ============================================================================
// MARK: - GPU Object-ID Picking (Atom)
// ============================================================================

/// Fragment output for the pick pass: writes atom ID to a R32Uint texture.
struct AtomPickFragmentOut {
    uint   objectID [[color(0)]];
    float  depth    [[depth(any)]];
};

/// Pick-pass fragment shader: same ray-sphere test as atomFragment,
/// but outputs the atom index instead of a shaded color.
/// 0xFFFFFFFF = background (no hit).
fragment AtomPickFragmentOut atomPickFragment(
    AtomVertexOut in [[stage_in]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    float2 xy = in.quadCoord * in.expandedRadius;
    float disc = in.radius * in.radius - dot(xy, xy);

    if (disc < 0.0) {
        discard_fragment();
    }

    float hitZ = in.viewCenter.z + sqrt(disc);
    if (hitZ >= -0.05) {
        discard_fragment();
    }

    if (uniforms.enableClipping) {
        float viewZ = -hitZ;
        if (viewZ < uniforms.clipNearZ || viewZ > uniforms.clipFarZ)
            discard_fragment();
    }

    float depth = viewZToDepth(hitZ, uniforms);
    if (depth < 0.0 || depth > 1.0) {
        discard_fragment();
    }

    AtomPickFragmentOut out;
    out.objectID = uint(in.atomIndex);
    out.depth = depth;
    return out;
}

// ============================================================================
// MARK: - Bond Impostor Cylinder
// ============================================================================

struct BondVertexOut {
    float4 position [[position]];
    float3 viewPosA;
    float3 viewPosB;
    float3 viewHitPos;
    float4 colorA;
    float4 colorB;
    float  radiusA;
    float  radiusB;
};

struct BondFragmentOut {
    float4 color [[color(0)]];
    float  depth [[depth(any)]];
};

vertex BondVertexOut bondVertex(
    uint vertexID   [[vertex_id]],
    uint instanceID [[instance_id]],
    constant BondInstance *instances [[buffer(BufferIndexInstances)]],
    constant Uniforms     &uniforms [[buffer(BufferIndexUniforms)]]
) {
    BondInstance inst = instances[instanceID];

    // Transform endpoints to view space
    float4 wA = uniforms.modelMatrix * float4(inst.positionA, 1.0);
    float4 wB = uniforms.modelMatrix * float4(inst.positionB, 1.0);
    float4 vA = uniforms.viewMatrix * wA;
    float4 vB = uniforms.viewMatrix * wB;

    float3 viewA = vA.xyz;
    float3 viewB = vB.xyz;

    // Build a frame around the bond axis in view space
    float3 axis = viewB - viewA;
    float bondLength = length(axis);
    float3 axisDir = axis / max(bondLength, 0.0001);

    // Find perpendicular directions
    float3 up = abs(axisDir.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 right = normalize(cross(axisDir, up));
    float3 upDir = cross(right, axisDir);

    float bondRadius = max(inst.radiusA, inst.radiusB);
    // Ensure minimum expansion of 0.06 Å so thin bonds remain visible at all angles
    float expand = max(bondRadius * 2.0, 0.06);

    // Early behind-camera, Z-slab, and conservative NDC frustum culling
    float minZ = min(-viewA.z, -viewB.z);
    float maxZ = max(-viewA.z, -viewB.z);
    bool culled = (maxZ + expand <= 0.05);
    if (!culled && uniforms.enableClipping) {
        if (maxZ + expand < uniforms.clipNearZ || minZ - expand > uniforms.clipFarZ) {
            culled = true;
        }
    }
    if (!culled) {
        float3 mid = 0.5 * (viewA + viewB);
        float4 midClip = uniforms.projectionMatrix * float4(mid, 1.0);
        if (midClip.w > 0.0) {
            float boundR = 0.5 * bondLength + expand;
            float p00 = uniforms.projectionMatrix[0][0];
            float p11 = uniforms.projectionMatrix[1][1];
            float rx = sqrt(p00 * p00 + 1.0) * boundR;
            float ry = sqrt(p11 * p11 + 1.0) * boundR;
            if (abs(midClip.x) > midClip.w + rx || abs(midClip.y) > midClip.w + ry) {
                culled = true;
            }
        }
    }
    if (culled) {
        BondVertexOut out;
        out.position   = float4(2.0, 2.0, 2.0, 1.0);
        out.viewPosA   = viewA;
        out.viewPosB   = viewB;
        out.viewHitPos = viewA;
        out.colorA     = inst.colorA;
        out.colorB     = inst.colorB;
        out.radiusA    = inst.radiusA;
        out.radiusB    = inst.radiusB;
        return out;
    }

    // 14-vertex closed cube triangle strip covering all 4 side faces AND both end caps.
    // Corner bits: bit0 = +right, bit1 = +upDir, bit2 = endpoint B (vs A).
    constexpr uint8_t cubeStrip[14] = {3, 2, 7, 6, 4, 2, 0, 3, 1, 7, 5, 4, 1, 0};
    uint8_t corner = cubeStrip[min(vertexID, 13u)];
    float sx = (corner & 1u) ? 1.0 : -1.0;
    float sy = (corner & 2u) ? 1.0 : -1.0;
    bool isB = (corner & 4u) != 0u;

    float3 basePos = isB ? (viewB + axisDir * expand) : (viewA - axisDir * expand);
    float3 vertexPos = basePos + right * (sx * expand) + upDir * (sy * expand);

    BondVertexOut out;
    out.position   = uniforms.projectionMatrix * float4(vertexPos, 1.0);
    out.viewPosA   = viewA;
    out.viewPosB   = viewB;
    out.viewHitPos = vertexPos;
    out.colorA     = inst.colorA;
    out.colorB     = inst.colorB;
    out.radiusA    = inst.radiusA;
    out.radiusB    = inst.radiusB;
    return out;
}

fragment BondFragmentOut bondFragment(
    BondVertexOut in [[stage_in]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    // True perspective ray from eye (origin in view space) through the bounding box fragment.
    float3 ro = float3(0.0);
    float hitLenSq = dot(in.viewHitPos, in.viewHitPos);
    if (hitLenSq < 1e-8) {
        discard_fragment();
    }
    float3 rd = in.viewHitPos * rsqrt(hitLenSq);

    float3 pa = in.viewPosA;
    float3 pb = in.viewPosB;
    float3 ba = pb - pa;
    float baba = dot(ba, ba);
    float3 oc = ro - pa;

    float radius = max(in.radiusA, in.radiusB);

    // Degenerate bond (coincident endpoints): no axis to intersect against.
    if (baba < 1e-8) {
        discard_fragment();
    }

    float bard = dot(ba, rd);
    float baoc = dot(ba, oc);

    float k2 = baba - bard * bard;
    float k1 = baba * dot(oc, rd) - baoc * bard;
    float k0 = baba * dot(oc, oc) - baoc * baoc - radius * radius * baba;

    float disc = k1 * k1 - k2 * k0;
    // Axis parallel to the view ray: k2 -> 0 makes t = x/0 (NaN/Inf under fast
    // math, so the range test below is unreliable). Only the caps are visible.
    bool axisAlongRay = k2 <= 1e-6 * baba;
    if (!axisAlongRay && disc < 0.0) {
        discard_fragment();
    }

    float t = axisAlongRay ? -1.0 : (-k1 - sqrt(disc)) / k2;
    float y = baoc + t * bard;

    // Check if hit is within cylinder length and in front of camera
    if (axisAlongRay || t <= 0.0 || y < 0.0 || y > baba) {
        // Test both end caps and pick the closest valid front-facing cap
        float3 capNormA = normalize(-ba);
        float bestTc = 1e30;
        float3 bestHitC = float3(0.0);
        float3 bestCapNorm = capNormA;
        float4 bestCapColor = in.colorA;

        float denomA = dot(rd, capNormA);
        if (abs(denomA) > 0.0001) {
            float tc = dot(pa - ro, capNormA) / denomA;
            float3 hitC = ro + rd * tc;
            if (tc > 0.0 && hitC.z < -0.05 && dot(hitC - pa, hitC - pa) <= radius * radius) {
                bestTc = tc;
                bestHitC = hitC;
                bestCapNorm = capNormA;
                bestCapColor = in.colorA;
            }
        }
        float3 capNormB = -capNormA;
        float denomB = -denomA;
        if (abs(denomB) > 0.0001) {
            float tc = dot(pb - ro, capNormB) / denomB;
            float3 hitC = ro + rd * tc;
            if (tc > 0.0 && tc < bestTc && hitC.z < -0.05 && dot(hitC - pb, hitC - pb) <= radius * radius) {
                bestTc = tc;
                bestHitC = hitC;
                bestCapNorm = capNormB;
                bestCapColor = in.colorB;
            }
        }
        if (bestTc < 1e29) {
            if (uniforms.enableClipping) {
                float vz = -bestHitC.z;
                if (vz < uniforms.clipNearZ || vz > uniforms.clipFarZ)
                    discard_fragment();
            }
            float depth = viewZToDepth(bestHitC.z, uniforms);
            if (depth < 0.0 || depth > 1.0) {
                discard_fragment();
            }
            float3 litCap;
            if (uniforms.lightingMode == 0) {
                float NdotV = max(bestCapNorm.z, 0.0);
                litCap = bestCapColor.rgb * (0.60 + 0.40 * NdotV);
            } else {
                float3 lightDir = uniforms.lightDirection;
                float NdotL = max(dot(bestCapNorm, lightDir), 0.0);
                litCap = bestCapColor.rgb * (uniforms.ambientIntensity + NdotL * uniforms.lightColor);
            }
            BondFragmentOut out;
            out.color = float4(depthCue(litCap, -bestHitC.z, uniforms), bestCapColor.a);
            out.depth = depth;
            return out;
        }
        discard_fragment();
    }

    // Hit point on cylinder body
    float3 hitPoint = ro + rd * t;
    if (hitPoint.z >= -0.05) {
        discard_fragment();
    }

    // Z-slab clipping
    if (uniforms.enableClipping) {
        float viewZ = -hitPoint.z;
        if (viewZ < uniforms.clipNearZ || viewZ > uniforms.clipFarZ)
            discard_fragment();
    }

    float depth = viewZToDepth(hitPoint.z, uniforms);
    if (depth < 0.0 || depth > 1.0) {
        discard_fragment();
    }

    float invBaba = 1.0 / baba;
    float param = y * invBaba;
    float3 normal = normalize(oc + t * rd - ba * param);

    // Color gradient from A to B at midpoint
    float4 baseColor = param < 0.5 ? in.colorA : in.colorB;

    // Lighting
    float3 viewDir = float3(0.0, 0.0, 1.0);
    float3 litColor;

    if (uniforms.lightingMode == 0) {
        float NdotV = max(normal.z, 0.0);
        litColor = baseColor.rgb * (0.60 + 0.40 * NdotV);
    } else {
        float3 lightDir = uniforms.lightDirection;
        float NdotL = max(dot(normal, lightDir), 0.0);
        float3 halfVec = normalize(lightDir + viewDir);
        float NdotH = max(dot(normal, halfVec), 0.0);
        float s2 = NdotH * NdotH;
        float s4 = s2 * s2;
        float s8 = s4 * s4;
        float s16 = s8 * s8;
        float specular = (s16 * s16) * 0.4;
        litColor = baseColor.rgb * (uniforms.ambientIntensity + NdotL * uniforms.lightColor)
                 + specular * uniforms.lightColor;
    }

    BondFragmentOut out;
    out.color = float4(depthCue(litColor, -hitPoint.z, uniforms), baseColor.a);
    out.depth = depth;
    return out;
}

// ============================================================================
// MARK: - Ribbon Rendering
// ============================================================================

struct RibbonVertexOut {
    float4 position [[position]];
    float3 normal;
    float4 color;
    float3 viewPos;
    float2 texCoord;
    uint   flags;
};

vertex RibbonVertexOut ribbonVertex(
    uint vertexID [[vertex_id]],
    device const RibbonVertex *vertices [[buffer(BufferIndexVertices)]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    RibbonVertexOut out;
    RibbonVertex v = vertices[vertexID];

    float4 viewPos = uniforms.viewMatrix * (uniforms.modelMatrix * float4(v.position, 1.0));

    out.position = uniforms.projectionMatrix * viewPos;
    out.normal = normalize((uniforms.normalMatrix * float4(v.normal, 0.0)).xyz);
    out.color = v.color;
    out.viewPos = viewPos.xyz;
    out.texCoord = v.texCoord;
    out.flags = v.flags;

    return out;
}

fragment float4 ribbonFragment(
    RibbonVertexOut in [[stage_in]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    // Z-slab clipping via function constant so clipping-off compiles without discard_fragment(),
    // preserving Apple Silicon TBDR Hidden Surface Removal (HSR).
    if (kEnableClipping) {
        float viewZ = -in.viewPos.z;
        if (viewZ < uniforms.clipNearZ || viewZ > uniforms.clipFarZ)
            discard_fragment();
    }

    float3 normal = normalize(in.normal);
    float3 viewDir = normalize(-in.viewPos);

    float3 color;
    if (uniforms.lightingMode == 0) {
        // Uniform lighting
        float ndv = dot(normal, viewDir);
        float NdotV = max(ndv, 0.0);
        float backNdotV = max(-ndv, 0.0) * 0.4;
        color = in.color.rgb * (0.55 + 0.45 * (NdotV + backNdotV));
    } else {
        // Directional Blinn-Phong with two-sided lighting (lightDirection already in view space).
        float3 lightDir = uniforms.lightDirection;
        float3 halfVec = normalize(lightDir + viewDir);

        float ambient = uniforms.ambientIntensity;
        float ndl = dot(normal, lightDir);
        float diffuse = max(ndl, 0.0);
        float backDiffuse = max(-ndl, 0.0) * 0.4;
        float NdotH = max(dot(normal, halfVec), 0.0);
        float s2 = NdotH * NdotH;
        float s4 = s2 * s2;
        float s8 = s4 * s4;
        float s16 = s8 * s8;
        float specular = (s16 * s16 * s16) * 0.5; // NdotH^48

        color = in.color.rgb * (ambient + (diffuse + backDiffuse) * uniforms.lightColor)
              + specular * uniforms.lightColor;
    }

    if (in.flags & 1) {
        color = mix(color, kSelectedResidueColor, 0.35 + 0.3 * uniforms.selectionFlash);
    }

    color = depthCue(color, -in.viewPos.z, uniforms);
    // The ribbon is opaque (it fills the depth buffer first), so it fades in from the background.
    color = mix(backgroundColorBehind(in.position, uniforms), color, uniforms.ribbonReveal);
    return float4(color, in.color.a);
}

// ============================================================================
// MARK: - Interaction Line Rendering (dashed lines)
// ============================================================================

struct InteractionVertexOut {
    float4 position [[position]];
    float4 color;
    float  dashCoord; // along the line, in dash periods (one dash + one gap); negative = solid
};

/// Renders interaction lines as screen-space billboard quads (triangle strip,
/// 4 vertices per instance) so they have visible thickness regardless of zoom.
vertex InteractionVertexOut interactionLineVertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    constant InteractionLineVertex *lines [[buffer(BufferIndexInstances)]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    InteractionVertexOut out;
    InteractionLineVertex line = lines[instanceID];

    // Transform endpoints to view space and clip against near plane (viewZ >= 0.1)
    // to prevent clip.w <= 0 bowties/explosions when zooming inside pockets.
    float3 vA = (uniforms.viewMatrix * (uniforms.modelMatrix * float4(line.positionA, 1.0))).xyz;
    float3 vB = (uniforms.viewMatrix * (uniforms.modelMatrix * float4(line.positionB, 1.0))).xyz;
    const float nearZ = -0.1;
    if (vA.z > nearZ && vB.z > nearZ) {
        out.position = float4(2.0, 2.0, 2.0, 1.0);
        out.color = line.color;
        out.dashCoord = -1.0;
        return out;
    }
    if (vA.z > nearZ) {
        float t = (nearZ - vA.z) / (vB.z - vA.z);
        vA = mix(vA, vB, t);
    } else if (vB.z > nearZ) {
        float t = (nearZ - vB.z) / (vA.z - vB.z);
        vB = mix(vB, vA, t);
    }

    float4 clipA = uniforms.projectionMatrix * float4(vA, 1.0);
    float4 clipB = uniforms.projectionMatrix * float4(vB, 1.0);

    // Convert NDC to pixel coordinates for aspect-correct line thickness
    float2 halfVP = max(uniforms.viewportSize * 0.5, float2(1.0));
    float2 pxA = (clipA.xy / clipA.w) * halfVP;
    float2 pxB = (clipB.xy / clipB.w) * halfVP;

    float2 dir = pxB - pxA;
    float len = length(dir);
    dir = len > 1e-4 ? dir / len : float2(1.0, 0.0);
    float2 perpPx = float2(-dir.y, dir.x);
    float2 offsetNDC = (perpPx * 2.0) / halfVP; // 2 px half-width

    // Triangle strip: 0=A-perp, 1=A+perp, 2=B-perp, 3=B+perp
    bool isB = (vertexID >= 2);
    float side = (vertexID % 2 == 0) ? -1.0 : 1.0;

    float4 clipPos = isB ? clipB : clipA;
    clipPos.xy += side * offsetNDC * clipPos.w;

    out.position = clipPos;
    out.color = line.color;
    if (line.dashLength > 0.0) {
        // A whole number of periods minus the last gap, so the line starts and ends on a dash.
        float periods = max(round(distance(line.positionA, line.positionB) / (2.0 * line.dashLength)), 1.0);
        out.dashCoord = isB ? periods - 0.5 : 0.0;
    } else {
        out.dashCoord = -1.0;
    }

    return out;
}

fragment float4 interactionLineFragment(InteractionVertexOut in [[stage_in]]) {
    // Dashed pattern: discard the gap half of each period
    if (in.dashCoord >= 0.0 && fract(in.dashCoord) > 0.5) discard_fragment();

    return in.color;
}

// ============================================================================
// MARK: - Grid Box Wireframe
// ============================================================================

struct GridBoxVertexOut {
    float4 position [[position]];
    float4 color;
};

// Renders each line segment as a screen-space quad (2 triangles, 6 vertices per edge).
// Input: pairs of GridBoxVertex (A, B) per edge. vertex_id encodes which quad corner.
vertex GridBoxVertexOut gridBoxVertex(
    uint vertexID [[vertex_id]],
    constant GridBoxVertex *vertices [[buffer(BufferIndexVertices)]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    // 6 vertices per edge (2 triangles): indices 0-5 map to quad corners
    uint edgeIndex = vertexID / 6;
    uint cornerID  = vertexID % 6;
    // Quad corners: 0=A-, 1=A+, 2=B+, 3=A-, 4=B+, 5=B-
    const uint quadMap[6] = {0, 1, 2, 0, 2, 3};
    uint quad = quadMap[cornerID];
    bool isB   = (quad >= 2);          // endpoint B vs A
    float side = (quad == 1 || quad == 2) ? 1.0 : -1.0;  // +/- offset

    uint vtxA = edgeIndex * 2;
    uint vtxB = edgeIndex * 2 + 1;

    float3 vA = (uniforms.viewMatrix * (uniforms.modelMatrix * float4(vertices[vtxA].position, 1.0))).xyz;
    float3 vB = (uniforms.viewMatrix * (uniforms.modelMatrix * float4(vertices[vtxB].position, 1.0))).xyz;
    const float nearZ = -0.1;
    if (vA.z > nearZ && vB.z > nearZ) {
        GridBoxVertexOut out;
        out.position = float4(2.0, 2.0, 2.0, 1.0);
        out.color = vertices[vtxA].color;
        return out;
    }
    if (vA.z > nearZ) {
        float t = (nearZ - vA.z) / (vB.z - vA.z);
        vA = mix(vA, vB, t);
    } else if (vB.z > nearZ) {
        float t = (nearZ - vB.z) / (vA.z - vB.z);
        vB = mix(vB, vA, t);
    }

    float4 clipA = uniforms.projectionMatrix * float4(vA, 1.0);
    float4 clipB = uniforms.projectionMatrix * float4(vB, 1.0);

    // Pixel-space direction & perpendicular (guards degenerate axis-aligned edges & aspect skew)
    float2 halfVP = max(uniforms.viewportSize * 0.5, float2(1.0));
    float2 pxA = (clipA.xy / clipA.w) * halfVP;
    float2 pxB = (clipB.xy / clipB.w) * halfVP;
    float2 diff = pxB - pxA;
    float len = length(diff);
    if (len < 1e-4) {
        GridBoxVertexOut out;
        out.position = float4(2.0, 2.0, 2.0, 1.0);
        out.color = vertices[vtxA].color;
        return out;
    }
    float2 dir = diff / len;
    float2 perpPx = float2(-dir.y, dir.x);
    float2 offsetNDC = (perpPx * max(uniforms.gridLineWidth * 0.5, 0.5)) / halfVP;

    float4 clip = isB ? clipB : clipA;
    clip.xy += offsetNDC * side * clip.w;

    GridBoxVertexOut out;
    out.position = clip;
    out.color = vertices[vtxA].color;
    return out;
}

fragment float4 gridBoxFragment(GridBoxVertexOut in [[stage_in]]) {
    return in.color;
}

// ============================================================================
// MARK: - Molecular Surface Rendering
// ============================================================================

// Must match GPUSurfaceVertex in SurfaceGenerator.swift
struct SurfaceVertexIn {
    packed_float3 position;
    packed_float3 normal;
    float4 color;
};

struct SurfaceVertexOut {
    float4 position [[position]];
    float3 normal;
    float4 color;
    float3 viewPos;
};

vertex SurfaceVertexOut surfaceVertex(
    uint vertexID [[vertex_id]],
    device const SurfaceVertexIn *vertices [[buffer(BufferIndexVertices)]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    SurfaceVertexOut out;
    SurfaceVertexIn v = vertices[vertexID];

    float3 pos = float3(v.position);
    float3 norm = float3(v.normal);

    float4 viewPos = uniforms.viewMatrix * (uniforms.modelMatrix * float4(pos, 1.0));

    out.position = uniforms.projectionMatrix * viewPos;
    out.normal = normalize((uniforms.normalMatrix * float4(norm, 0.0)).xyz);
    out.color = v.color;
    out.viewPos = viewPos.xyz;

    return out;
}

fragment float4 surfaceFragment(
    SurfaceVertexOut in [[stage_in]],
    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]]
) {
    // Z-slab clipping via function constant so clipping-off restores Apple Silicon TBDR HSR.
    if (kEnableClipping) {
        float viewZ = -in.viewPos.z;
        if (viewZ < uniforms.clipNearZ || viewZ > uniforms.clipFarZ)
            discard_fragment();
    }

    float3 normal = normalize(in.normal);
    float3 viewDir = normalize(-in.viewPos);

    float3 color;
    if (uniforms.lightingMode == 0) {
        // Uniform lighting with soft shading
        float ndv = dot(normal, viewDir);
        float NdotV = max(ndv, 0.0);
        float backNdotV = max(-ndv, 0.0) * 0.3;
        color = in.color.rgb * (0.50 + 0.50 * (NdotV + backNdotV));
    } else {
        // Directional Blinn-Phong with two-sided lighting (lightDirection already in view space).
        float3 lightDir = uniforms.lightDirection;
        float3 halfVec = normalize(lightDir + viewDir);

        float ambient = uniforms.ambientIntensity;
        float ndl = dot(normal, lightDir);
        float diffuse = max(ndl, 0.0);
        float backDiffuse = max(-ndl, 0.0) * 0.3;
        float NdotH = max(dot(normal, halfVec), 0.0);
        float s2 = NdotH * NdotH;
        float s4 = s2 * s2;
        float s8 = s4 * s4;
        float s16 = s8 * s8;
        float specular = (s16 * s16) * 0.4; // NdotH^32

        color = in.color.rgb * (ambient + (diffuse + backDiffuse) * uniforms.lightColor)
              + specular * uniforms.lightColor;
    }

    color = depthCue(color, -in.viewPos.z, uniforms);
    float alpha = uniforms.surfaceOpacity > 0.0 ? uniforms.surfaceOpacity : in.color.a;
    return float4(color, alpha);
}
