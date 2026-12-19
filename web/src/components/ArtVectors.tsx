import React from "react";

export function XMarkIcon({ className = "w-3.5 h-3.5" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
      className={className}
    >
      <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
    </svg>
  );
}

const ACCENT_CYCLE = ["#FF5A36", "#2563EB", "#059669", "#7C3AED", "#F59E0B"];

/**
 * Bright, colorful 35mm Luma Film Strip scrolling across sunlit cream paper
 */
export function LumaFilmStrip() {
  const frames = [0, 1, 2, 3, 4, 5, 6, 7];
  const renderFrame = (seed: number, keyPrefix: string) => {
    const accent = ACCENT_CYCLE[seed % ACCENT_CYCLE.length];
    const cells: React.ReactNode[] = [];
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 10; c++) {
        const isBorder = r === 0 || r === 5 || c === 0 || c === 9;
        const on = isBorder
          ? (r + c) % 2 === 0
          : ((r * 13 + c * 7 + seed * 19) % 3) !== 0;
        cells.push(
          <rect
            key={`${r}-${c}`}
            x={8 + c * 11}
            y={10 + r * 11}
            width="9.5"
            height="9.5"
            rx="1.5"
            fill={isBorder ? (on ? accent : "#EFECE4") : on ? "#12141A" : "#EFECE4"}
            fillOpacity={isBorder ? (on ? 0.9 : 1) : on ? 0.85 : 1}
          />
        );
      }
    }
    return (
      <div
        key={`${keyPrefix}-${seed}`}
        className="shrink-0 w-[138px] h-[94px] border-r border-[#E6E1D8] relative bg-white flex flex-col justify-between px-1.5 py-1.5"
      >
        <div className="flex justify-between px-1">
          {[0, 1, 2, 3, 4].map((p) => (
            <span
              key={p}
              className="w-2.5 h-1.5 rounded-sm bg-[#E6E1D8]"
            />
          ))}
        </div>
        <svg viewBox="0 0 126 84" className="w-full h-[66px]">
          {cells}
        </svg>
        <div className="flex justify-between items-center px-1">
          {[0, 1, 2, 3, 4].map((p) => (
            <span
              key={p}
              className="w-2.5 h-1.5 rounded-sm bg-[#E6E1D8]"
            />
          ))}
        </div>
      </div>
    );
  };

  return (
    <div className="relative w-full overflow-hidden border-y border-[#E6E1D8] bg-white">
      <div className="flex w-max animate-film-marquee">
        {frames.map((f) => renderFrame(f, "a"))}
        {frames.map((f) => renderFrame(f, "b"))}
      </div>
      {/* Sweeping vibrant cobalt optical scanline */}
      <div className="pointer-events-none absolute inset-y-0 left-0 w-24 bg-gradient-to-r from-transparent via-[#2563EB]/20 to-transparent animate-scan-h">
        <div className="w-[2px] h-full mx-auto bg-[#2563EB] shadow-[0_0_12px_rgba(37,99,235,0.6)]" />
      </div>
      <div className="pointer-events-none absolute inset-y-0 left-0 w-14 bg-gradient-to-r from-[#FAF8F4] to-transparent" />
      <div className="pointer-events-none absolute inset-y-0 right-0 w-14 bg-gradient-to-l from-[#FAF8F4] to-transparent" />
    </div>
  );
}

/**
 * Stage 01 (Coral): Luma-Only Video Shards + Reed-Solomon FEC
 */
export function VectorStageLuma({ className = "w-full h-36" }: { className?: string }) {
  const blocks: React.ReactNode[] = [];
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 8; c++) {
      const isBorder = r === 0 || r === 5 || c === 0 || c === 7;
      const isDark = isBorder ? (r + c) % 2 === 0 : ((r * 5 + c * 3) % 2) === 0;
      blocks.push(
        <rect
          key={`${r}-${c}`}
          x={22 + c * 14}
          y={20 + r * 14}
          width="11.5"
          height="11.5"
          rx="2"
          fill={isBorder ? (isDark ? "#FF5A36" : "#FFF1ED") : isDark ? "#12141A" : "#EFECE4"}
        />
      );
    }
  }

  return (
    <svg viewBox="0 0 320 128" fill="none" className={className}>
      <rect x="14" y="12" width="128" height="104" rx="10" fill="#FFFFFF" stroke="#FF5A36" strokeOpacity="0.35" strokeWidth="1.2" />
      {blocks}
      <line x1="20" y1="22" x2="136" y2="22" stroke="#FF5A36" strokeWidth="2" className="animate-scan-v" />
      <path
        d="M150 64 H192"
        stroke="#FF5A36"
        strokeWidth="1.6"
        strokeDasharray="5 5"
        className="animate-dash-flow"
      />
      <rect x="198" y="22" width="104" height="84" rx="10" fill="#FFF5F2" stroke="#FF5A36" strokeOpacity="0.35" strokeWidth="1.2" />
      <path
        d="M208 66 Q220 34, 232 66 T256 66 T280 66 T294 66"
        stroke="#FF5A36"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeDasharray="7 5"
        className="animate-dash-flow"
      />
      <text x="208" y="38" fill="#FF5A36" fontSize="8.5" fontWeight="700" fontFamily="monospace">
        RS(255, 204)
      </text>
      <text x="208" y="96" fill="#5A5F6D" fontSize="7.5" fontFamily="monospace">
        +25% H.264 FEC
      </text>
    </svg>
  );
}

/**
 * Stage 02 (Cobalt): Optical Prism Demux -> WebCodecs Hardware VideoDecoder
 */
export function VectorStageWebCodecs({ className = "w-full h-36" }: { className?: string }) {
  return (
    <svg viewBox="0 0 320 128" fill="none" className={className}>
      <path
        d="M18 64 H104"
        stroke="#2563EB"
        strokeWidth="2"
        strokeDasharray="6 5"
        className="animate-dash-flow"
      />
      <rect x="18" y="46" width="36" height="36" rx="8" fill="#EFF6FF" stroke="#2563EB" strokeWidth="1.4" />
      <polygon points="32,56 44,64 32,72" fill="#2563EB" />
      <text x="20" y="96" fill="#2563EB" fontSize="8" fontWeight="700" fontFamily="monospace">
        X MP4
      </text>

      {/* Glass Prism */}
      <polygon
        points="154,18 106,108 202,108"
        fill="#EFF6FF"
        stroke="#2563EB"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <polygon
        points="154,38 122,96 186,96"
        fill="#DBEAFE"
        stroke="#60A5FA"
        strokeWidth="1"
        strokeDasharray="3 3"
      />

      {/* Refracted colorful rays */}
      <path
        d="M174 56 L298 34"
        stroke="#2563EB"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeDasharray="7 5"
        className="animate-dash-flow"
      />
      <path d="M182 72 L298 72" stroke="#059669" strokeOpacity="0.45" strokeWidth="1.4" />
      <path d="M188 86 L298 102" stroke="#F59E0B" strokeOpacity="0.45" strokeWidth="1.4" />

      <text x="218" y="28" fill="#2563EB" fontSize="8.5" fontWeight="700" fontFamily="monospace">
        Y-PLANE (LUMA)
      </text>
      <text x="236" y="68" fill="#059669" fontSize="7.5" fontFamily="monospace">
        NV12 / I420
      </text>
      <text x="236" y="98" fill="#5A5F6D" fontSize="7.5" fontFamily="monospace">
        HARDWARE GPU
      </text>
    </svg>
  );
}

/**
 * Stage 03 (Mint): SHA-256 Verification & Browser-Private Sandbox (Zero Disk Downloads)
 */
export function VectorStageOpfs({ className = "w-full h-36" }: { className?: string }) {
  return (
    <svg viewBox="0 0 320 128" fill="none" className={className}>
      <g className="animate-orbit-slow">
        <circle cx="92" cy="64" r="44" stroke="#059669" strokeOpacity="0.25" strokeWidth="1.5" strokeDasharray="5 6" />
        <circle cx="92" cy="20" r="4" fill="#059669" />
      </g>
      <g className="animate-orbit-reverse">
        <circle cx="92" cy="64" r="30" stroke="#10B981" strokeOpacity="0.55" strokeWidth="1.5" strokeDasharray="12 6" />
        <circle cx="122" cy="64" r="3" fill="#2563EB" />
      </g>
      <polygon
        points="92,44 110,54 110,74 92,84 74,74 74,54"
        fill="#ECFDF5"
        stroke="#059669"
        strokeWidth="1.8"
      />
      <text x="79" y="67" fill="#059669" fontSize="8" fontWeight="700" fontFamily="monospace">
        SHA
      </text>

      <path
        d="M144 64 H190"
        stroke="#059669"
        strokeWidth="1.8"
        strokeDasharray="5 5"
        className="animate-dash-flow"
      />

      {[0, 1, 2].map((i) => (
        <g key={i} transform={`translate(198, ${24 + i * 26})`}>
          <rect width="104" height="20" rx="6" fill="#FFFFFF" stroke="#059669" strokeOpacity={0.35 + i * 0.2} strokeWidth="1.2" />
          <rect x="6" y="6" width={36 + i * 16} height="8" rx="3" fill={i === 2 ? "#059669" : "#A7F3D0"} />
          <text x="72" y="13" fill="#5A5F6D" fontSize="7" fontFamily="monospace">
            0{i} ✓
          </text>
        </g>
      ))}
    </svg>
  );
}

/**
 * Stage 04 (Violet): Local WebGPU / WASM Neural Lattice (All OS & Mobile)
 */
export function VectorStageWebGpu({ className = "w-full h-36" }: { className?: string }) {
  const nodes = [
    { cx: 48, cy: 36, color: "#FF5A36" },
    { cx: 48, cy: 92, color: "#2563EB" },
    { cx: 126, cy: 26, color: "#7C3AED" },
    { cx: 126, cy: 64, color: "#059669" },
    { cx: 126, cy: 102, color: "#F59E0B" },
    { cx: 204, cy: 46, color: "#2563EB" },
    { cx: 204, cy: 84, color: "#7C3AED" },
    { cx: 272, cy: 64, color: "#7C3AED" },
  ];
  const edges = [
    [0, 2], [0, 3], [1, 3], [1, 4],
    [2, 5], [3, 5], [3, 6], [4, 6],
    [5, 7], [6, 7],
  ];

  return (
    <svg viewBox="0 0 320 128" fill="none" className={className}>
      {edges.map(([a, b], idx) => (
        <line
          key={idx}
          x1={nodes[a].cx}
          y1={nodes[a].cy}
          x2={nodes[b].cx}
          y2={nodes[b].cy}
          stroke={idx % 2 === 0 ? "#7C3AED" : "#2563EB"}
          strokeOpacity={idx % 2 === 0 ? 0.55 : 0.25}
          strokeWidth={idx % 2 === 0 ? 1.8 : 1.2}
          strokeDasharray={idx % 2 === 0 ? "5 5" : undefined}
          className={idx % 2 === 0 ? "animate-dash-flow" : undefined}
        />
      ))}
      {nodes.map((n, idx) => (
        <g key={idx}>
          <circle
            cx={n.cx}
            cy={n.cy}
            r={idx === 7 ? 8.5 : 5.5}
            fill="#FFFFFF"
            stroke={n.color}
            strokeWidth="2"
          />
          <circle
            cx={n.cx}
            cy={n.cy}
            r={idx === 7 ? 3.5 : 2.2}
            fill={n.color}
            className="animate-pulse-node"
            style={{ animationDelay: `${idx * 0.22}s` }}
          />
        </g>
      ))}
      <text x="234" y="108" fill="#7C3AED" fontSize="8" fontWeight="700" fontFamily="monospace">
        0 EXT SERVERS
      </text>
      <text x="18" y="114" fill="#5A5F6D" fontSize="7.5" fontFamily="monospace">
        WEBGPU + WASM
      </text>
    </svg>
  );
}

/**
 * Compact bright colorful optical scanner widget for /embed decoding state
 */
export function OpticalScannerWidget({ active = true }: { active?: boolean }) {
  const cells: React.ReactNode[] = [];
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 14; c++) {
      const isBorder = r === 0 || r === 4 || c === 0 || c === 13;
      const accent = ACCENT_CYCLE[(r + c) % ACCENT_CYCLE.length];
      const on = isBorder ? (r + c) % 2 === 0 : ((r * 7 + c * 11) % 3) !== 0;
      cells.push(
        <rect
          key={`${r}-${c}`}
          x={6 + c * 12}
          y={6 + r * 12}
          width="10"
          height="10"
          rx="2"
          fill={isBorder ? (on ? accent : "#F3EFE8") : on ? "#12141A" : "#F3EFE8"}
          fillOpacity={isBorder ? 0.88 : on ? 0.8 : 1}
        />
      );
    }
  }

  return (
    <div className="relative w-full overflow-hidden rounded-xl border border-[#E6E1D8] bg-white p-1.5 shadow-sm">
      <svg viewBox="0 0 180 72" className="w-full h-14">
        {cells}
      </svg>
      {active && (
        <div className="pointer-events-none absolute inset-y-0 left-0 w-16 bg-gradient-to-r from-transparent via-[#2563EB]/25 to-transparent animate-scan-h">
          <div className="w-[2px] h-full mx-auto bg-[#2563EB] shadow-[0_0_10px_rgba(37,99,235,0.6)]" />
        </div>
      )}
    </div>
  );
}
