#pragma once

namespace skiff {
constexpr int dim = 128;
constexpr int kvHeads = 8;
constexpr int qHeads = 16;
constexpr int queries = 64;
constexpr int rows = queries * qHeads;
constexpr int pages = 16;
constexpr int tokens = 128;
constexpr int history = tokens * pages;
constexpr int kvStride = kvHeads * dim;
constexpr int qStride = qHeads * dim;
constexpr int plane = tokens * kvStride;
constexpr int layerWords = pages * 2 * plane;
constexpr int vecBlocks = 48;
constexpr int vecTile = 64;
constexpr int tileWords = vecTile * dim;
constexpr int cubeM = 32;  // 16 queries x 2 heads sharing one KV head
constexpr int cubeTiles = rows / cubeM;
constexpr int scores = rows * history;
constexpr int scratchBytes = scores * (4 + 2 * 2);
static_assert(qHeads == 2 * kvHeads && cubeM == 32 && cubeTiles == 32);
static_assert(history == 2048 && dim == tokens && vecTile * 2 == tokens);
static_assert(layerWords * 2 == (8 << 20) && scratchBytes == (16 << 20));
}  // namespace skiff
