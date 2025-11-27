import React, { useState, useEffect, useRef, useCallback } from "react";
import * as THREE from "three";
import ReactECharts from "echarts-for-react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Terminal,
  Activity,
  Cpu,
  Database,
  Play,
  Moon,
  Sun,
  Zap,
  Search,
  Minimize2,
  Maximize2,
  Plus,
  Trash2,
  ScanLine,
  MoveHorizontal,
  Target,
  Sigma,
} from "lucide-react";

/**
 * ==========================================
 * 类型定义 & 工具
 * ==========================================
 */

type Theme = "light" | "dark" | "holographic";

interface LogEntry {
  id: string;
  timestamp: string;
  type: "info" | "success" | "error" | "warn";
  message: string;
  details?: string;
}

interface Point2D {
  x: number;
  y: number;
}

type ExperimentType =
  | "lagrange"
  | "newton"
  | "linear-fit"
  | "trapezoid"
  | "romberg";

const THEMES: Record<Theme, any> = {
  holographic: {
    bg: "bg-black",
    text: "text-cyan-400",
    accent: "cyan",
    // 优化：降低模糊度 (sm)，增加透明感 (bg-gray-900/20)，以便透视星空
    glass: "bg-gray-900/20 backdrop-blur-sm border-cyan-500/30",
    shadow: "shadow-[0_0_15px_rgba(34,211,238,0.2)]",
    gridColor: "#22d3ee",
  },
  dark: {
    bg: "bg-gray-900",
    text: "text-gray-100",
    accent: "blue",
    glass: "bg-gray-800/80 backdrop-blur-md border-gray-700",
    shadow: "shadow-xl",
    gridColor: "#4b5563",
  },
  light: {
    bg: "bg-gray-50",
    text: "text-gray-900",
    accent: "indigo",
    glass: "bg-white/80 backdrop-blur-md border-gray-200",
    shadow: "shadow-lg",
    gridColor: "#e5e7eb",
  },
};

/**
 * ==========================================
 * 数值算法层 (TypeScript 实现)
 * ==========================================
 */

// 拉格朗日插值
const lagrange = (points: Point2D[], x: number): number => {
  let result = 0;
  for (let i = 0; i < points.length; i++) {
    let term = points[i].y;
    for (let j = 0; j < points.length; j++) {
      if (i !== j) {
        // 防止分母为0 (虽然UI层有控制，但算法层加保险)
        const denom = points[i].x - points[j].x;
        if (Math.abs(denom) < 1e-12) continue;
        term = (term * (x - points[j].x)) / denom;
      }
    }
    result += term;
  }
  return result;
};

// 牛顿插值 (差商表法)
const newton = (points: Point2D[], x: number): number => {
  const n = points.length;
  // 建立差商表
  const f: number[][] = Array(n)
    .fill(0)
    .map(() => Array(n).fill(0));

  // 0阶差商
  for (let i = 0; i < n; i++) f[i][0] = points[i].y;

  // k阶差商
  for (let j = 1; j < n; j++) {
    for (let i = 0; i < n - j; i++) {
      const denom = points[i + j].x - points[i].x;
      if (Math.abs(denom) < 1e-12) {
        f[i][j] = 0; // 简单的防错处理
      } else {
        f[i][j] = (f[i + 1][j - 1] - f[i][j - 1]) / denom;
      }
    }
  }

  // 计算多项式值
  let result = f[0][0];
  let term = 1;
  for (let i = 1; i < n; i++) {
    term *= x - points[i - 1].x;
    result += f[0][i] * term;
  }
  return result;
};

// 线性拟合 (最小二乘法)
const linearFit = (
  points: Point2D[]
): { a: number; b: number; equation: string } => {
  const n = points.length;
  let sumX = 0,
    sumY = 0,
    sumXY = 0,
    sumXX = 0;
  points.forEach((p) => {
    sumX += p.x;
    sumY += p.y;
    sumXY += p.x * p.y;
    sumXX += p.x * p.x;
  });

  const denominator = n * sumXX - sumX * sumX;
  if (Math.abs(denominator) < 1e-10)
    throw new Error("数据分布呈垂直线，无法进行线性拟合");

  const b = (n * sumXY - sumX * sumY) / denominator;
  const a = (sumY - b * sumX) / n;

  // y = a + bx
  const sign = b >= 0 ? "+" : "-";
  return {
    a,
    b,
    equation: `y = ${a.toFixed(4)} ${sign} ${Math.abs(b).toFixed(4)}x`,
  };
};

// 函数解析
const parseFunc = (funcStr: string): ((x: number) => number) => {
  try {
    const jsStr = funcStr
      .replace(/sin/g, "Math.sin")
      .replace(/cos/g, "Math.cos")
      .replace(/tan/g, "Math.tan")
      .replace(/exp/g, "Math.exp")
      .replace(/log/g, "Math.log") // ln
      .replace(/pow/g, "Math.pow")
      .replace(/sqrt/g, "Math.sqrt")
      .replace(/pi/gi, "Math.PI")
      .replace(/\^/g, "**");

    // 处理 sin(x)/x 在 x=0 处的极限
    if (funcStr.includes("/x") || funcStr.includes("/ x")) {
      return new Function(
        "x",
        `
            if (Math.abs(x) < 1e-10) return 1.0; // sin(x)/x limit at 0
            return ${jsStr};
        `
      ) as (x: number) => number;
    }

    return new Function("x", `return ${jsStr};`) as (x: number) => number;
  } catch (e) {
    throw new Error("函数表达式语法错误，请检查括号和运算符");
  }
};

// 复化梯形积分 (变步长自动控制误差)
const trapezoidal = (
  func: (x: number) => number,
  a: number,
  b: number,
  eps: number
): { result: number; steps: number } => {
  let n = 1;
  let h = b - a;
  let t1 = (h / 2) * (func(a) + func(b));
  let t2 = 0;
  let iter = 0;
  const maxIter = 25;

  while (iter < maxIter) {
    let sum = 0;
    // 计算新增节点的函数值和
    for (let i = 0; i < n; i++) {
      sum += func(a + (i + 0.5) * h);
    }
    // 递推公式
    t2 = 0.5 * t1 + (h / 2) * sum;

    // 精度检查
    if (Math.abs(t2 - t1) < eps) return { result: t2, steps: n * 2 };

    t1 = t2;
    h /= 2;
    n *= 2;
    iter++;
  }
  return { result: t2, steps: n };
};

// Romberg 积分
const romberg = (
  func: (x: number) => number,
  a: number,
  b: number,
  eps: number
): { result: number; steps: number } => {
  let h = b - a;
  const maxK = 15;
  const t: number[][] = Array(maxK)
    .fill(0)
    .map(() => Array(maxK).fill(0));

  // T0,0
  t[0][0] = (h / 2) * (func(a) + func(b));

  let k = 1;
  let n = 1;

  while (k < maxK) {
    // 1. 计算梯形值 T[k][0]
    let sum = 0;
    for (let i = 0; i < n; i++) sum += func(a + (i + 0.5) * h);
    t[k][0] = 0.5 * t[k - 1][0] + (h / 2) * sum;

    // 2. Richardson 外推计算 T[k][m]
    for (let m = 1; m <= k; m++) {
      const pow4m = Math.pow(4, m);
      t[k][m] = (pow4m * t[k][m - 1] - t[k - 1][m - 1]) / (pow4m - 1);
    }

    // 3. 精度检查 (对角线元素差)
    if (Math.abs(t[k][k] - t[k - 1][k - 1]) < eps) {
      return { result: t[k][k], steps: k };
    }

    h /= 2;
    n *= 2;
    k++;
  }
  return { result: t[k - 1][k - 1], steps: k };
};

/**
 * ==========================================
 * UI 组件
 * ==========================================
 */

const StarfieldBackground = ({ theme }: { theme: Theme }) => {
  const mountRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!mountRef.current) return;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      75,
      window.innerWidth / window.innerHeight,
      0.1,
      1000
    );
    camera.position.z = 1.5;
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    mountRef.current.appendChild(renderer.domElement);

    // 1. 创建圆形纹理
    const canvas = document.createElement("canvas");
    canvas.width = 32;
    canvas.height = 32;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.beginPath();
      ctx.arc(16, 16, 14, 0, 2 * Math.PI);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
    }
    const texture = new THREE.CanvasTexture(canvas);

    const count = 5000;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 20 * Math.cbrt(Math.random());
      const theta = Math.random() * 2 * Math.PI;
      const phi = Math.acos(2 * Math.random() - 1);
      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      positions[i * 3 + 2] = r * Math.cos(phi);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));

    const color =
      theme === "holographic"
        ? 0x22d3ee
        : theme === "dark"
        ? 0xffffff
        : 0x4f46e5;

    // 2. 使用标准 PointsMaterial 配合贴图
    const material = new THREE.PointsMaterial({
      color: color,
      size: 0.05,
      map: texture,
      transparent: true,
      opacity: 0.8,
      sizeAttenuation: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const points = new THREE.Points(geometry, material);
    points.rotation.z = Math.PI / 4;
    scene.add(points);

    let mouseX = 0,
      mouseY = 0;
    const handleMouseMove = (event: MouseEvent) => {
      mouseX = (event.clientX / window.innerWidth) * 2 - 1;
      mouseY = -(event.clientY / window.innerHeight) * 2 + 1;
    };
    const handleResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };
    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("resize", handleResize);

    let frameId: number;
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      points.rotation.x -= 0.001;
      points.rotation.y -= 0.0005;
      points.rotation.x += (mouseY * 0.2 - points.rotation.x) * 0.05;
      points.rotation.y += (mouseX * 0.2 - points.rotation.y) * 0.05;
      renderer.render(scene, camera);
    };
    animate();
    return () => {
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("resize", handleResize);
      cancelAnimationFrame(frameId);
      if (mountRef.current) mountRef.current.removeChild(renderer.domElement);
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      texture.dispose();
    };
  }, [theme]);
  return (
    <div ref={mountRef} className="absolute inset-0 z-0 pointer-events-none" />
  );
};

const StatsPanel = ({ theme }: { theme: Theme }) => {
  const [fps, setFps] = useState(60);
  const [cpu, setCpu] = useState(0);
  useEffect(() => {
    const interval = setInterval(() => {
      setFps(Math.floor(58 + Math.random() * 4));
      setCpu(Math.floor(10 + Math.random() * 15));
    }, 1000);
    return () => clearInterval(interval);
  }, []);
  const styles = THEMES[theme];
  return (
    <div
      className={`flex gap-4 p-2 rounded-lg text-xs font-mono border ${styles.glass} ${styles.text}`}
    >
      <div className="flex items-center gap-2">
        <Activity size={14} />
        <span>FPS: {fps}</span>
      </div>
      <div className="flex items-center gap-2">
        <Cpu size={14} />
        <span>CPU: {cpu}%</span>
      </div>
      <div className="flex items-center gap-2">
        <Database size={14} />
        <span>MEM: 128MB</span>
      </div>
    </div>
  );
};

const TerminalPanel = ({
  logs,
  theme,
  onClear,
}: {
  logs: LogEntry[];
  theme: Theme;
  onClear: () => void;
}) => {
  const [isOpen, setIsOpen] = useState(true);
  const [search, setSearch] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);
  const filteredLogs = logs.filter((l) =>
    l.message.toLowerCase().includes(search.toLowerCase())
  );
  const styles = {
    holographic:
      "bg-black/90 border-t-2 border-cyan-500 text-green-400 font-mono",
    dark: "bg-gray-900 border-t border-gray-700 text-gray-300",
    light: "bg-white border-t border-gray-200 text-gray-800",
  }[theme];

  return (
    <motion.div
      initial={{ height: 200 }}
      animate={{ height: isOpen ? 200 : 32 }}
      className={`fixed bottom-0 left-0 right-0 z-50 flex flex-col ${styles}`}
    >
      <div
        className="flex items-center justify-between px-4 h-8 bg-opacity-50 select-none cursor-pointer"
        onClick={() => setIsOpen(!isOpen)}
      >
        <div className="flex items-center gap-2 text-xs uppercase tracking-wider font-bold">
          <Terminal size={14} />
          <span>系统控制台 (SYSTEM CONSOLE)</span>
        </div>
        <div
          className="flex items-center gap-2"
          onClick={(e) => e.stopPropagation()}
        >
          {isOpen && (
            <div className="relative">
              <Search
                size={12}
                className="absolute left-2 top-1.5 opacity-50"
              />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索日志..."
                className="bg-transparent border border-current rounded px-6 py-0.5 text-xs outline-none opacity-50 focus:opacity-100"
              />
            </div>
          )}
          <button
            onClick={onClear}
            className="hover:opacity-100 opacity-50 px-2"
          >
            清空
          </button>
          {isOpen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
        </div>
      </div>
      <div className="flex-1 overflow-y-auto p-4 space-y-1 font-mono text-xs">
        {filteredLogs.length === 0 && (
          <div className="opacity-30 italic">系统就绪。等待计算指令...</div>
        )}
        {filteredLogs.map((log) => (
          <div key={log.id} className="flex gap-2">
            <span className="opacity-50">[{log.timestamp}]</span>
            <span
              className={`font-bold ${
                log.type === "error"
                  ? "text-red-500"
                  : log.type === "success"
                  ? "text-green-500"
                  : log.type === "warn"
                  ? "text-yellow-500"
                  : ""
              }`}
            >
              {log.type.toUpperCase()}
            </span>
            <span>{log.message}</span>
            {log.details && (
              <span className="opacity-70 ml-2">{log.details}</span>
            )}
          </div>
        ))}
        <div ref={endRef} />
      </div>
    </motion.div>
  );
};

/**
 * ==========================================
 * MAIN APPLICATION
 * ==========================================
 */

export default function App() {
  const [theme, setTheme] = useState<Theme>("holographic");
  const [activeExp, setActiveExp] = useState<ExperimentType>("lagrange");
  const [logs, setLogs] = useState<LogEntry[]>([]);

  // 默认数据设置
  const defaultPoints: Record<string, Point2D[]> = {
    lagrange: [
      { x: 0.4, y: -0.9163 },
      { x: 0.5, y: -0.6931 },
      { x: 0.6, y: -0.5108 },
      { x: 0.7, y: -0.3567 },
      { x: 0.8, y: -0.2231 },
    ],
    newton: [
      { x: 0.4, y: -0.9163 },
      { x: 0.5, y: -0.6931 },
      { x: 0.6, y: -0.5108 },
      { x: 0.7, y: -0.3567 },
      { x: 0.8, y: -0.2231 },
    ],
    "linear-fit": [
      { x: 0, y: 1 },
      { x: 0.125, y: 0.997 },
      { x: 0.25, y: 0.99 },
      { x: 0.375, y: 0.977 },
      { x: 0.5, y: 0.954 },
      { x: 0.625, y: 0.936 },
      { x: 0.75, y: 0.909 },
      { x: 0.875, y: 0.877 },
      { x: 1.0, y: 0.841 },
    ],
  };

  const defaultFuncs: Record<string, string> = {
    trapezoid: "sin(x)/x",
    romberg: "sin(x)/x",
  };

  const defaultBounds: Record<string, { a: number; b: number }> = {
    trapezoid: { a: 0, b: 1 },
    romberg: { a: 0, b: 1 },
  };

  const defaultTargetX: Record<string, number> = {
    lagrange: 0.54,
    newton: 0.54,
    "linear-fit": 0.5,
  };

  // 状态
  const [points, setPoints] = useState<Point2D[]>(defaultPoints["lagrange"]);
  const [targetX, setTargetX] = useState<number>(0.54);
  const [funcStr, setFuncStr] = useState("sin(x)/x");
  const [bounds, setBounds] = useState({ a: 0, b: 1 });
  const [tolerance, setTolerance] = useState<number>(1e-6);

  // 绘图视野状态
  const [plotBounds, setPlotBounds] = useState({ min: 0, max: 1 });

  const [result, setResult] = useState<any>(null);

  const log = useCallback(
    (msg: string, type: LogEntry["type"] = "info", details?: string) => {
      setLogs((prev) => [
        ...prev,
        {
          id: Math.random().toString(36),
          timestamp: new Date().toLocaleTimeString(),
          type,
          message: msg,
          details,
        },
      ]);
    },
    []
  );

  const toggleTheme = () => {
    setTheme((curr) => {
      if (curr === "holographic") return "light";
      if (curr === "light") return "dark";
      return "holographic";
    });
  };

  // 切换实验时重置数据
  useEffect(() => {
    setResult(null);
    if (["lagrange", "newton", "linear-fit"].includes(activeExp)) {
      setPoints(defaultPoints[activeExp] || defaultPoints["lagrange"]);
      setTargetX(defaultTargetX[activeExp] || 0.5);

      // 自动调整视野
      const pts = defaultPoints[activeExp] || defaultPoints["lagrange"];
      const xs = pts.map((p) => p.x);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const padding = (maxX - minX) * 0.2 || 0.5;
      setPlotBounds({ min: minX - padding, max: maxX + padding });
    } else if (["trapezoid", "romberg"].includes(activeExp)) {
      setFuncStr(defaultFuncs[activeExp] || "sin(x)/x");
      const bds = defaultBounds[activeExp] || { a: 0, b: 1 };
      setBounds(bds);

      // 自动调整视野
      const padding = Math.abs(bds.b - bds.a) * 0.2 || 0.5;
      setPlotBounds({
        min: Math.min(bds.a, bds.b) - padding,
        max: Math.max(bds.a, bds.b) + padding,
      });
    }
  }, [activeExp]);

  // 自动缩放功能
  const autoScale = () => {
    if (["trapezoid", "romberg"].includes(activeExp)) {
      const padding = Math.abs(bounds.b - bounds.a) * 0.2 || 1;
      setPlotBounds({
        min: Math.min(bounds.a, bounds.b) - padding,
        max: Math.max(bounds.a, bounds.b) + padding,
      });
    } else {
      if (points.length === 0) return;
      const xs = points.map((p) => p.x);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const padding = (maxX - minX) * 0.2 || 1;
      setPlotBounds({ min: minX - padding, max: maxX + padding });
    }
    log("视图已自动缩放适应数据", "info");
  };

  // 通用曲线生成器
  const generateCurve = (
    func: (x: number) => number,
    start: number,
    end: number,
    samples: number = 300
  ) => {
    const curve = [];
    const step = (end - start) / samples;
    const safeStep = step === 0 ? 0.01 : step;

    for (let x = start; x <= end; x += safeStep) {
      curve.push([x, func(x)]);
    }
    curve.push([end, func(end)]);
    return curve;
  };

  const runExperiment = () => {
    const start = performance.now();
    try {
      let res;
      // 确保绘图范围有效
      const drawMin = isNaN(plotBounds.min) ? -10 : plotBounds.min;
      const drawMax = isNaN(plotBounds.max) ? 10 : plotBounds.max;

      switch (activeExp) {
        case "lagrange": {
          if (points.length < 2) throw new Error("至少需要2个数据点进行插值");
          const curve = generateCurve(
            (x) => lagrange(points, x),
            drawMin,
            drawMax
          );
          const val = lagrange(points, targetX);
          res = { curve, val, target: targetX, type: "interpolation" };
          log(
            `拉格朗日插值计算完成`,
            "success",
            `验证点 x0=${targetX}, f(x0)=${val.toFixed(6)}`
          );
          break;
        }
        case "newton": {
          if (points.length < 2) throw new Error("至少需要2个数据点进行插值");
          const curve = generateCurve(
            (x) => newton(points, x),
            drawMin,
            drawMax
          );
          const val = newton(points, targetX);
          res = { curve, val, target: targetX, type: "interpolation" };
          log(
            `牛顿插值计算完成`,
            "success",
            `验证点 x0=${targetX}, f(x0)=${val.toFixed(6)}`
          );
          break;
        }
        case "linear-fit": {
          if (points.length < 2) throw new Error("至少需要2个数据点进行拟合");
          const { a, b, equation } = linearFit(points);
          const curve = generateCurve((x) => a + b * x, drawMin, drawMax, 2);
          res = { curve, equation, type: "fit" };
          log(`线性拟合完成`, "success", equation);
          break;
        }
        case "trapezoid": {
          const f = parseFunc(funcStr);
          const { result: r, steps } = trapezoidal(
            f,
            bounds.a,
            bounds.b,
            tolerance
          );
          const fullCurve = generateCurve(f, drawMin, drawMax);
          const areaCurve = generateCurve(f, bounds.a, bounds.b, 200);
          res = {
            curve: fullCurve,
            areaCurve,
            val: r,
            steps,
            type: "integration",
          };
          log(
            `复化梯形积分完成`,
            "success",
            `I ≈ ${r.toFixed(8)} (精度ε=${tolerance})`
          );
          break;
        }
        case "romberg": {
          const f = parseFunc(funcStr);
          const { result: r, steps } = romberg(
            f,
            bounds.a,
            bounds.b,
            tolerance
          );
          const fullCurve = generateCurve(f, drawMin, drawMax);
          const areaCurve = generateCurve(f, bounds.a, bounds.b, 200);
          res = {
            curve: fullCurve,
            areaCurve,
            val: r,
            steps,
            type: "integration",
          };
          log(
            `Romberg积分完成`,
            "success",
            `I ≈ ${r.toFixed(8)} (k=${steps}, 精度ε=${tolerance})`
          );
          break;
        }
      }
      setResult(res);
    } catch (e: any) {
      log("计算失败", "error", e.message);
    }
    const duration = performance.now() - start;
    if (duration > 10)
      log(`性能监控`, "warn", `耗时: ${duration.toFixed(2)}ms`);
  };

  const getChartOption = () => {
    const t = THEMES[theme];
    const isDark = theme !== "light";
    const textColor = isDark ? "#ccc" : "#333";

    const titleMap: Record<string, string> = {
      lagrange: "拉格朗日插值 (Lagrange)",
      newton: "牛顿插值 (Newton)",
      "linear-fit": "线性拟合 (Linear Fit)",
      trapezoid: "复化梯形积分 (Trapezoidal)",
      romberg: "Romberg 积分",
    };

    return {
      backgroundColor: "transparent",
      title: {
        text: titleMap[activeExp] || activeExp.toUpperCase(),
        textStyle: {
          color:
            t.accent === "cyan"
              ? "#22d3ee"
              : t.accent === "indigo"
              ? "#4f46e5"
              : "#3b82f6",
        },
        left: "center",
      },
      tooltip: { trigger: "axis" },
      grid: { top: 60, right: 40, bottom: 40, left: 60 },
      xAxis: {
        type: "value",
        name: "x",
        min: plotBounds.min,
        max: plotBounds.max,
        splitLine: { lineStyle: { color: t.gridColor, opacity: 0.1 } },
        axisLabel: { color: textColor },
      },
      yAxis: {
        type: "value",
        name: "y",
        splitLine: { lineStyle: { color: t.gridColor, opacity: 0.1 } },
        axisLabel: { color: textColor },
      },
      legend: {
        bottom: 0,
        textStyle: { color: textColor },
        data: ["实验数据/函数", "拟合曲线/轨迹", "积分区域", "验证结果点"],
      },
      series: [
        {
          name: "实验数据/函数",
          type: ["linear-fit", "lagrange", "newton"].includes(activeExp)
            ? "scatter"
            : "line",
          data: points.map((p) => [p.x, p.y]),
          symbolSize: 10,
          itemStyle: { color: "#ef4444" },
          symbol: ["trapezoid", "romberg"].includes(activeExp)
            ? "none"
            : "circle",
          lineStyle: { opacity: 0 },
        },
        result?.curve && {
          name: "拟合曲线/轨迹",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: result.curve,
          lineStyle: { width: 3, shadowBlur: 10, shadowColor: t.accent },
          itemStyle: { color: t.accent === "cyan" ? "#22d3ee" : "#4f46e5" },
        },
        result?.areaCurve && {
          name: "积分区域",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: result.areaCurve,
          lineStyle: { width: 0 },
          areaStyle: {
            color: new THREE.Color(
              t.accent === "cyan" ? "#22d3ee" : "#4f46e5"
            ).getStyle(),
            opacity: 0.3,
          },
          itemStyle: { color: "transparent" },
        },
        result?.val &&
          result.type === "interpolation" && {
            name: "验证结果点",
            type: "effectScatter",
            data: [[result.target, result.val]],
            symbolSize: 20,
            rippleEffect: { brushType: "stroke" },
            itemStyle: { color: "#facc15" },
          },
      ].filter(Boolean),
    };
  };

  const navItems = [
    { id: "lagrange", label: "拉格朗日插值" },
    { id: "newton", label: "牛顿插值" },
    { id: "linear-fit", label: "线性拟合" },
    { id: "trapezoid", label: "复化梯形积分" },
    { id: "romberg", label: "Romberg 积分" },
  ];

  const currentStyles = THEMES[theme];

  return (
    <div
      className={`w-full h-screen relative overflow-hidden transition-colors duration-300 ${currentStyles.bg} ${currentStyles.text}`}
    >
      <StarfieldBackground theme={theme} />

      {/* Top Bar */}
      <div className="absolute top-0 left-0 right-0 h-16 z-20 flex items-center justify-between px-6 pointer-events-none">
        <div className="flex items-center gap-4 pointer-events-auto">
          <div
            className={`p-2 rounded-full ${currentStyles.glass} ${currentStyles.shadow}`}
          >
            <Zap
              className={
                theme === "holographic" ? "text-cyan-400" : "text-current"
              }
            />
          </div>
          <h1 className="text-xl font-bold tracking-widest uppercase">
            数值分析平台 <span className="text-xs opacity-50">v2.1 Pro</span>
          </h1>
        </div>

        <div className="flex items-center gap-4 pointer-events-auto">
          <StatsPanel theme={theme} />
          <button
            onClick={toggleTheme}
            className={`p-2 rounded-full transition-all ${currentStyles.glass} hover:bg-opacity-100`}
          >
            {theme === "holographic" ? (
              <Zap size={20} />
            ) : theme === "dark" ? (
              <Moon size={20} />
            ) : (
              <Sun size={20} />
            )}
          </button>
        </div>
      </div>

      {/* Main Layout */}
      <div className="relative z-10 flex h-full pt-16 pb-32">
        <div
          className={`w-72 flex flex-col gap-2 p-4 border-r ${currentStyles.glass} border-r-transparent overflow-y-auto`}
        >
          <div className="text-xs font-bold opacity-50 mb-2">
            实验项目 (第二章 & 第三章)
          </div>
          {navItems.map((item) => (
            <motion.button
              key={item.id}
              whileHover={{ x: 5, backgroundColor: "rgba(125,125,125,0.1)" }}
              whileTap={{ scale: 0.95 }}
              onClick={() => setActiveExp(item.id as ExperimentType)}
              className={`p-3 text-left rounded border-l-2 transition-all ${
                activeExp === item.id
                  ? `border-${currentStyles.accent}-500 bg-white/5`
                  : "border-transparent opacity-60 hover:opacity-100"
              }`}
            >
              {item.label}
            </motion.button>
          ))}

          {/* Controls */}
          <div className={`mt-6 p-4 rounded ${currentStyles.glass}`}>
            {/* 绘图视野设置 */}
            <div className="mb-6 pb-4 border-b border-gray-600/30">
              <h3 className="text-xs font-bold mb-3 flex items-center gap-2">
                <ScanLine size={14} /> 绘图视野 (X轴范围)
              </h3>
              <div className="grid grid-cols-2 gap-2 mb-2">
                <label className="text-xs">
                  <span className="opacity-50 block mb-1">最小 X</span>
                  <input
                    type="number"
                    value={isNaN(plotBounds.min) ? "" : plotBounds.min}
                    onChange={(e) =>
                      setPlotBounds((p) => ({
                        ...p,
                        min: parseFloat(e.target.value),
                      }))
                    }
                    className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 outline-none focus:border-cyan-500"
                  />
                </label>
                <label className="text-xs">
                  <span className="opacity-50 block mb-1">最大 X</span>
                  <input
                    type="number"
                    value={isNaN(plotBounds.max) ? "" : plotBounds.max}
                    onChange={(e) =>
                      setPlotBounds((p) => ({
                        ...p,
                        max: parseFloat(e.target.value),
                      }))
                    }
                    className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 outline-none focus:border-cyan-500"
                  />
                </label>
              </div>
              <button
                onClick={autoScale}
                className="w-full text-xs flex items-center justify-center gap-1 border border-dashed border-gray-500 py-1 opacity-60 hover:opacity-100 hover:border-cyan-500 hover:text-cyan-400 transition-colors"
              >
                <MoveHorizontal size={12} /> 自动缩放适应数据
              </button>
            </div>

            <h3 className="text-xs font-bold mb-4 flex items-center gap-2 border-b border-gray-600/30 pb-2">
              <Activity size={14} /> 实验参数输入
            </h3>

            {/* 插值 & 拟合: 共享的数据点输入 */}
            {["lagrange", "newton", "linear-fit"].includes(activeExp) && (
              <div className="space-y-3">
                <div className="flex justify-between items-center text-xs opacity-70">
                  <span>数据节点 (xi, yi)</span>
                  <button
                    onClick={() =>
                      setPoints([...points, { x: points.length, y: 0 }])
                    }
                    className="flex items-center gap-1 hover:text-cyan-400"
                  >
                    <Plus size={10} /> 添加节点
                  </button>
                </div>
                <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                  {points.map((p, i) => (
                    <div key={i} className="flex gap-2 items-center">
                      <span className="text-[10px] opacity-40 w-3">{i}</span>
                      <input
                        type="number"
                        value={isNaN(p.x) ? "" : p.x}
                        onChange={(e) => {
                          const newPts = [...points];
                          newPts[i].x = parseFloat(e.target.value);
                          setPoints(newPts);
                        }}
                        placeholder="x"
                        className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 text-xs focus:border-cyan-500 outline-none"
                      />
                      <input
                        type="number"
                        value={isNaN(p.y) ? "" : p.y}
                        onChange={(e) => {
                          const newPts = [...points];
                          newPts[i].y = parseFloat(e.target.value);
                          setPoints(newPts);
                        }}
                        placeholder="y"
                        className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 text-xs focus:border-cyan-500 outline-none"
                      />
                      <button
                        onClick={() => {
                          if (points.length > 2) {
                            const newPts = points.filter((_, idx) => idx !== i);
                            setPoints(newPts);
                          }
                        }}
                        className="opacity-50 hover:opacity-100 hover:text-red-400"
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  ))}
                </div>
                {["lagrange", "newton"].includes(activeExp) && (
                  <div className="mt-4 pt-2 border-t border-gray-600/30">
                    <div className="text-xs opacity-70 mb-1 flex items-center gap-1 text-cyan-400">
                      <Target size={12} /> 验证点 x0 (预测目标):
                    </div>
                    <input
                      type="number"
                      value={isNaN(targetX) ? "" : targetX}
                      onChange={(e) => setTargetX(parseFloat(e.target.value))}
                      className="w-full bg-transparent border border-cyan-500/50 rounded px-2 py-1 text-xs focus:border-cyan-500 outline-none font-mono"
                    />
                  </div>
                )}
              </div>
            )}

            {/* 积分参数输入 */}
            {["trapezoid", "romberg"].includes(activeExp) && (
              <div className="space-y-4">
                <div>
                  <div className="text-xs opacity-70 mb-1">被积函数 f(x):</div>
                  <input
                    value={funcStr}
                    onChange={(e) => setFuncStr(e.target.value)}
                    placeholder="例如: sin(x) + x"
                    className="w-full bg-transparent border border-gray-600 rounded px-2 py-2 font-mono text-xs focus:border-cyan-500 outline-none"
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <label className="text-xs">
                    <span className="opacity-70 block mb-1">积分下限 a</span>
                    <input
                      type="number"
                      value={isNaN(bounds.a) ? "" : bounds.a}
                      onChange={(e) =>
                        setBounds({ ...bounds, a: parseFloat(e.target.value) })
                      }
                      className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 focus:border-cyan-500 outline-none"
                    />
                  </label>
                  <label className="text-xs">
                    <span className="opacity-70 block mb-1">积分上限 b</span>
                    <input
                      type="number"
                      value={isNaN(bounds.b) ? "" : bounds.b}
                      onChange={(e) =>
                        setBounds({ ...bounds, b: parseFloat(e.target.value) })
                      }
                      className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 focus:border-cyan-500 outline-none"
                    />
                  </label>
                </div>
                <div>
                  <div className="text-xs opacity-70 mb-1 flex items-center gap-1">
                    <Sigma size={12} /> 精度阈值 (ε):
                  </div>
                  <input
                    type="number"
                    value={isNaN(tolerance) ? "" : tolerance}
                    onChange={(e) => setTolerance(parseFloat(e.target.value))}
                    className="w-full bg-transparent border border-gray-600 rounded px-2 py-1 text-xs focus:border-cyan-500 outline-none font-mono"
                    step="1e-7"
                  />
                </div>
              </div>
            )}

            <motion.button
              whileTap={{ scale: 0.95 }}
              onClick={runExperiment}
              className={`w-full mt-6 py-2 flex items-center justify-center gap-2 rounded font-bold shadow-lg transition-all ${
                theme === "holographic"
                  ? "bg-gradient-to-r from-cyan-900/50 to-blue-900/50 border border-cyan-500 text-cyan-400 hover:bg-cyan-900/80"
                  : "bg-blue-600 text-white hover:bg-blue-700"
              }`}
            >
              <Play size={14} fill="currentColor" /> 开始计算
            </motion.button>
          </div>
        </div>

        <div className="flex-1 p-6 relative flex flex-col min-w-0">
          <div
            className={`w-full h-full rounded-2xl overflow-hidden border relative z-10 ${currentStyles.glass} ${currentStyles.shadow}`}
          >
            <ReactECharts
              option={getChartOption()}
              style={{ height: "100%", width: "100%" }}
              theme={theme === "light" ? undefined : "dark"}
            />
          </div>
          <AnimatePresence>
            {result && (
              <motion.div
                initial={{ x: 100, opacity: 0, scale: 0.8 }}
                animate={{ x: 0, opacity: 1, scale: 1 }}
                exit={{ x: 100, opacity: 0 }}
                className={`absolute top-10 right-10 p-6 rounded-xl border backdrop-blur-xl z-30 min-w-[200px] ${
                  theme === "holographic"
                    ? "bg-black/80 border-cyan-500 text-cyan-400 shadow-[0_0_20px_rgba(34,211,238,0.2)]"
                    : theme === "dark"
                    ? "bg-gray-800 border-gray-600 text-white shadow-xl"
                    : "bg-white border-gray-200 text-gray-900 shadow-xl"
                }`}
              >
                <div className="text-xs font-bold opacity-70 mb-2 uppercase border-b border-current/20 pb-1">
                  计算结果
                </div>
                <div className="text-3xl font-mono font-bold tracking-tighter break-all">
                  {result.val !== undefined
                    ? result.val.toFixed(6)
                    : result.equation || "完成"}
                </div>
                {result.steps && (
                  <div className="text-xs mt-2 opacity-80">
                    迭代步数: {result.steps}
                  </div>
                )}
                {result.target !== undefined && (
                  <div className="text-xs mt-1 opacity-80">
                    验证点 x0 = {result.target.toFixed(4)}
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
      <TerminalPanel logs={logs} theme={theme} onClear={() => setLogs([])} />
    </div>
  );
}
