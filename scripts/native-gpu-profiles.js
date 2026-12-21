"use strict";

/** Producer order is stable because local and CI builds walk these profiles in sequence.
 * @type {ReadonlyArray<string>} */
const gpuProfileBuildOrder = Object.freeze([ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]);

/** Sorted keys are used for descriptor and inventory comparisons.
 * @type {ReadonlyArray<string>} */
const gpuProfilesSorted = Object.freeze([ ...gpuProfileBuildOrder ].sort());

/** @type {ReadonlyArray<string>} */
const acppGpuProfiles = Object.freeze(gpuProfileBuildOrder.filter(profile => profile.startsWith("acpp-")));

module.exports = { acppGpuProfiles, gpuProfileBuildOrder, gpuProfilesSorted };
