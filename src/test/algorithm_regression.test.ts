/**
 * 算法层回归用例：位姿分解的正交性、相对焦距单位、帧间单应的组合语义。
 */
import { describe, expect, it } from 'vitest';
import { decomposeHomography, intrinsicsFromImage, type Intrinsics } from '../core/camera';
import { estimateRelativeFocal, type CameraCapabilities } from '../core/devices';
import { applyHomography, multiply3x3, type Point2D } from '../core/homography';

const mul = (m: number[], n: number[]): number[] => {
  const o = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      o[r * 3 + c] = m[r * 3] * n[c] + m[r * 3 + 1] * n[3 + c] + m[r * 3 + 2] * n[6 + c];
    }
  }
  return o;
};

/** 构造一个已知位姿对应的 地面→图像 单应：H = K [R 第1列, R 第2列, t=-R·C] */
function makeGroundTruth(): {
  H: number[];
  intrinsics: Intrinsics;
  center: [number, number, number];
} {
  const f = 1200;
  const intrinsics = intrinsicsFromImage(f, 1920, 1080);
  const a = (30 * Math.PI) / 180;
  const b = (20 * Math.PI) / 180;
  const Rz = [Math.cos(b), -Math.sin(b), 0, Math.sin(b), Math.cos(b), 0, 0, 0, 1];
  const Rx = [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];
  const R = mul(Rx, Rz);
  const center: [number, number, number] = [0.12, -0.08, 1.35];
  const t = [
    -(R[0] * center[0] + R[1] * center[1] + R[2] * center[2]),
    -(R[3] * center[0] + R[4] * center[1] + R[5] * center[2]),
    -(R[6] * center[0] + R[7] * center[1] + R[8] * center[2]),
  ];
  const K = [f, 0, 960, 0, f, 540, 0, 0, 1];
  return {
    H: mul(K, [R[0], R[1], t[0], R[3], R[4], t[1], R[6], R[7], t[2]]),
    intrinsics,
    center,
  };
}

const rotationColumns = (rot: number[]): number[][] =>
  [0, 1, 2].map((j) => [rot[j], rot[3 + j], rot[6 + j]]);
const dot = (u: number[], v: number[]) => u.reduce((s, x, i) => s + x * v[i], 0);

describe('单应分解：列尺度不一致时仍须返回合法旋转', () => {
  it('理想单应可精确还原位姿', () => {
    const { H, intrinsics, center } = makeGroundTruth();
    const pose = decomposeHomography(H, intrinsics)!.pose;
    expect(Math.hypot(...pose.center.map((v, i) => v - center[i]))).toBeLessThan(1e-6);
  });

  it('扰动单应（|h1| ≠ |h2|）下旋转仍正交、相机中心不失真', () => {
    const { H, intrinsics, center } = makeGroundTruth();
    // 模拟 DLT/噪声造成的两列尺度差异：h1 放大 3%，h2 缩小 2%
    const noisy = [...H];
    for (const k of [0, 3, 6]) noisy[k] *= 1.03;
    for (const k of [1, 4, 7]) noisy[k] *= 0.98;

    const pose = decomposeHomography(noisy, intrinsics)!.pose;
    const cols = rotationColumns(pose.rotation);
    for (const c of cols) expect(Math.hypot(...c)).toBeCloseTo(1, 6);
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 3; j++) expect(Math.abs(dot(cols[i], cols[j]))).toBeLessThan(1e-6);
    }
    expect(Math.hypot(...pose.center.map((v, i) => v - center[i]))).toBeLessThan(0.1);
  });
});

describe('estimateRelativeFocal：未知标签时的单位', () => {
  const caps = (focalLengthMM: number | null): CameraCapabilities => ({
    deviceId: 'x', focalLengthMM, maxZoom: null, width: null, height: null,
  });

  it('毫米焦距需折算成相对主摄倍率，不能直接当倍率返回', () => {
    expect(estimateRelativeFocal(caps(26), 'camera 1')).toBeCloseTo(1, 6);
    expect(estimateRelativeFocal(caps(52), 'camera 2')).toBeCloseTo(2, 6);
    expect(estimateRelativeFocal(caps(null), 'camera 3')).toBe(1);
  });

  it('标签命中时仍按镜头先验', () => {
    expect(estimateRelativeFocal(caps(26), '超广角 camera')).toBe(0.5);
    expect(estimateRelativeFocal(caps(26), '长焦 5x camera')).toBe(3);
  });
});

describe('帧间单应必须与标定的地面→图像单应组合', () => {
  /** 帧间像素单应：上一帧 → 当前帧（平移 +12,-8 像素） */
  const frameH: number[] = [1, 0, 12, 0, 1, -8, 0, 0, 1];
  const groundToImage = makeGroundTruth().H;

  it('组合单应与「先投影再帧间变换」等价', () => {
    const composed = multiply3x3(frameH, groundToImage);
    const groundPoints: Point2D[] = [
      { x: 0, y: 0 }, { x: 0.21, y: 0 }, { x: 0.21, y: 0.297 }, { x: 1.2, y: 2.4 },
    ];
    for (const g of groundPoints) {
      const firstFrame = applyHomography(groundToImage, g)!;
      const twoSteps = applyHomography(frameH, firstFrame)!;
      const direct = applyHomography(composed, g)!;
      expect(direct.x).toBeCloseTo(twoSteps.x, 6);
      expect(direct.y).toBeCloseTo(twoSteps.y, 6);
      // 旧实现把帧间像素单应当成地面→图像单应，量纲完全不同
      const wrong = applyHomography(frameH, g)!;
      expect(Math.hypot(wrong.x - twoSteps.x, wrong.y - twoSteps.y)).toBeGreaterThan(100);
    }
  });
});


describe('estimateRelativeFocal：主摄等效焦距基线', () => {
  const caps = (focalLengthMM: number | null): CameraCapabilities => ({
    deviceId: 'x', focalLengthMM, maxZoom: null, width: null, height: null,
  });

  it('以设备实际主摄等效焦距折算，而不是固定 26mm', () => {
    // 主摄 52mm 的设备：52mm 镜头应为 1×，78mm 长焦应为 1.5×
    expect(estimateRelativeFocal(caps(52), 'camera 1', 52)).toBeCloseTo(1, 6);
    expect(estimateRelativeFocal(caps(78), 'camera 2', 52)).toBeCloseTo(1.5, 6);
    expect(estimateRelativeFocal(caps(78), 'camera 2', 26)).toBeCloseTo(3, 6);
  });

  it('基线未知或非法时退回 26mm', () => {
    expect(estimateRelativeFocal(caps(52), 'camera 2')).toBeCloseTo(2, 6);
    expect(estimateRelativeFocal(caps(52), 'camera 2', 0)).toBeCloseTo(2, 6);
    expect(estimateRelativeFocal(caps(null), 'camera 2', 52)).toBe(1);
  });
});
