// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared between the app and Metal. Each undirected bond is listed
// at both endpoints so a thread writes only the gradient of its own atom.
struct PocketEdge {
    unsigned neighbor;
    float stiffness;
    float length;
};

struct PocketParams {
    unsigned atoms, sites, iterations;
    float initialNormSquared;
    unsigned siteOffset;
};

struct PocketResult {
    unsigned status, calls;
    float interaction, residual;
};

enum PocketStatus : unsigned {
    PocketSuccess = 1,
    PocketInvalid,
    PocketLineSearchFailed,
    PocketIterationLimit,
    PocketBadCurvature
};

enum : unsigned {
    pocketHistory = 6,
    pocketVectors = 5 + 2 * pocketHistory
};
