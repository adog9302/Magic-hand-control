import {
    ImageSegmenter,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const segmenterModel =
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";
const wasmPath =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const STAR_COUNT = 500;
const DUST_COUNT = 60;
const nebulaColors = ["#7B2FF7", "#00C2D1", "#FF4FA3"];
const runeGlyphs = [
    "ᚠ", "ᚢ", "ᚦ", "ᚨ", "ᚱ", "ᚲ", "ᚷ", "ᚹ", "ᚺ", "ᚾ", "ᛁ", "ᛃ",
    "ᛇ", "ᛈ", "ᛉ", "ᛊ", "ᛏ", "ᛒ", "ᛖ", "ᛗ", "ᛚ", "ᛜ", "ᛞ", "ᛟ",
    "ᚠ", "ᚢ", "ᚦ", "ᚨ", "ᚱ", "ᚲ", "ᚷ", "ᚹ", "ᚺ", "ᚾ", "ᛁ", "ᛃ"
];
const outputCanvas = document.createElement("canvas");
const maskSourceCanvas = document.createElement("canvas");
const maskCanvas = document.createElement("canvas");
const softMaskCanvas = document.createElement("canvas");
const glowCanvas = document.createElement("canvas");
const bodyCanvas = document.createElement("canvas");
const nebulaCanvas = document.createElement("canvas");
const starCanvas = document.createElement("canvas");
const outerCircleCanvas = document.createElement("canvas");
const innerCircleCanvas = document.createElement("canvas");
const particles = [];
const stars = [];
const nebulae = [];

let segmenter = null;
let initialization = null;
let audioContext = null;
let maskPixels = null;
let maskWidth = 0;
let maskHeight = 0;
let personBounds = null;
let faceGeometry = null;
let segmentationPending = false;
let lastSegmentationAt = 0;
let segmentationGeneration = 0;
let maskDirty = true;
let textureDirty = true;
let circleDirty = true;
let gestureStartedAt = 0;
let gestureLatched = false;
let powerOn = false;
let transition = null;
let viewportWidth = 0;
let viewportHeight = 0;
let segmenterStatus = "not-started";
let maskReceived = false;
let maskHasForeground = null;
let maskForegroundPixels = 0;
let lastMaskAt = 0;
let lastDebugSnapshot = null;
const debugErrors = [];

function createCanvas(canvas, width, height) {
    canvas.width = width;
    canvas.height = height;
    return canvas.getContext("2d");
}

function distance(a, b, aspectRatio) {
    return Math.hypot((a.x - b.x) * aspectRatio, a.y - b.y);
}

function isFingerExtended(landmarks, tipIndex, pipIndex, aspectRatio) {
    return distance(landmarks[tipIndex], landmarks[0], aspectRatio) >
        distance(landmarks[pipIndex], landmarks[0], aspectRatio) * 1.08;
}

function inspectCosmosGesture(landmarks, aspectRatio) {
    if (!Array.isArray(landmarks) || landmarks.length < 21) {
        return {
            valid: false,
            fingers: { index: null, middle: null, ring: null, pinky: null },
            extensionRatios: {},
            thumbFolded: null,
            thumbRatio: null,
            fingersTogether: null,
            fingerRatios: []
        };
    }

    const fingers = {
        index: isFingerExtended(landmarks, 8, 6, aspectRatio),
        middle: isFingerExtended(landmarks, 12, 10, aspectRatio),
        ring: isFingerExtended(landmarks, 16, 14, aspectRatio),
        pinky: isFingerExtended(landmarks, 20, 18, aspectRatio)
    };
    const extensionRatios = {
        index: distance(landmarks[8], landmarks[0], aspectRatio) /
            Math.max(distance(landmarks[6], landmarks[0], aspectRatio), 0.000001),
        middle: distance(landmarks[12], landmarks[0], aspectRatio) /
            Math.max(distance(landmarks[10], landmarks[0], aspectRatio), 0.000001),
        ring: distance(landmarks[16], landmarks[0], aspectRatio) /
            Math.max(distance(landmarks[14], landmarks[0], aspectRatio), 0.000001),
        pinky: distance(landmarks[20], landmarks[0], aspectRatio) /
            Math.max(distance(landmarks[18], landmarks[0], aspectRatio), 0.000001)
    };
    const palmCenter = {
        x: (landmarks[0].x + landmarks[5].x + landmarks[9].x +
            landmarks[13].x + landmarks[17].x) / 5,
        y: (landmarks[0].y + landmarks[5].y + landmarks[9].y +
            landmarks[13].y + landmarks[17].y) / 5
    };
    const palmWidth = distance(landmarks[5], landmarks[17], aspectRatio);
    const thumbDistance = distance(landmarks[4], palmCenter, aspectRatio);
    const thumbRatio = palmWidth > 0
        ? thumbDistance / palmWidth
        : null;
    const thumbFolded =
        palmWidth > 0 &&
        thumbDistance < palmWidth * 0.72;
    const fingerDistances = [
        distance(landmarks[8], landmarks[12], aspectRatio),
        distance(landmarks[12], landmarks[16], aspectRatio),
        distance(landmarks[16], landmarks[20], aspectRatio)
    ];
    const fingerRatios = fingerDistances.map(value =>
        palmWidth > 0 ? value / palmWidth : null
    );
    const fingerBases = [5, 9, 13, 17];
    const fingerTips = [8, 12, 16, 20];
    const fingerAxes = fingerBases.map((baseIndex, index) => {
        const dx = (landmarks[fingerTips[index]].x - landmarks[baseIndex].x) *
            aspectRatio;
        const dy = landmarks[fingerTips[index]].y - landmarks[baseIndex].y;
        const length = Math.hypot(dx, dy);
        return length > 0
            ? { x: dx / length, y: dy / length }
            : null;
    });
    const fingerLateralDistances = [0, 1, 2].map(index => {
        const firstAxis = fingerAxes[index];
        const secondAxis = fingerAxes[index + 1];
        if (!firstAxis || !secondAxis) return Infinity;
        const axisX = firstAxis.x + secondAxis.x;
        const axisY = firstAxis.y + secondAxis.y;
        const axisLength = Math.hypot(axisX, axisY);
        if (!axisLength) return Infinity;
        const unitX = axisX / axisLength;
        const unitY = axisY / axisLength;
        const deltaX =
            (landmarks[fingerTips[index + 1]].x -
                landmarks[fingerTips[index]].x) * aspectRatio;
        const deltaY = landmarks[fingerTips[index + 1]].y -
            landmarks[fingerTips[index]].y;
        return Math.abs(deltaX * unitY - deltaY * unitX);
    });
    const fingerLateralRatios = fingerLateralDistances.map(value =>
        palmWidth > 0 && Number.isFinite(value) ? value / palmWidth : null
    );
    const fingersTogether = palmWidth > 0 &&
        fingerLateralDistances.every(value => value < palmWidth * 0.38);

    return {
        valid: true,
        fingers,
        extensionRatios,
        thumbFolded,
        thumbRatio,
        fingersTogether,
        fingerRatios,
        fingerLateralRatios,
        complete: Object.values(fingers).every(Boolean) &&
            thumbFolded &&
            fingersTogether
    };
}

function errorText(error) {
    if (error && typeof error === "object" && "message" in error) {
        return `${error.name || "Error"}: ${error.message}`;
    }
    return String(error);
}

function reportError(source, error) {
    const message = errorText(error);
    if (!debugErrors.some(item =>
        item.source === source && item.message === message
    )) {
        debugErrors.push({
            source,
            message,
            time: new Date().toLocaleTimeString()
        });
    }
    refreshDebugPanel();
}

function showDebug() {
    const panel = document.getElementById("cosmosDebug");
    if (panel) panel.hidden = false;
    refreshDebugPanel();
}

function hideDebug() {
    const panel = document.getElementById("cosmosDebug");
    if (panel) panel.hidden = true;
}

function displayPass(value) {
    if (value === null || value === undefined) return "N/A";
    return value ? "ผ่าน" : "ไม่ผ่าน";
}

function formatGestureChecks(gesture, label) {
    const lines = [`${label}: ${gesture.valid ? "ตรวจพบ landmarks" : "ไม่พบมือที่ติดตาม"}`];
    if (!gesture.valid) return lines.join("\n");
    for (const [name, title] of [
        ["index", "นิ้วชี้ตรง"],
        ["middle", "นิ้วกลางตรง"],
        ["ring", "นิ้วนางตรง"],
        ["pinky", "นิ้วก้อยตรง"]
    ]) {
        lines.push(
            `  ${title}: ${displayPass(gesture.fingers[name])} ` +
            `(อัตราส่วน ${gesture.extensionRatios[name].toFixed(2)}; ต้อง > 1.08)`
        );
    }
    lines.push(
        `  นิ้วโป้งพับ: ${displayPass(gesture.thumbFolded)} ` +
        `(ระยะ/ฝ่ามือ ${gesture.thumbRatio?.toFixed(2) ?? "N/A"}; ต้อง < 0.72)`
    );
    lines.push(
        `  สี่นิ้วชิดกัน: ${displayPass(gesture.fingersTogether)} ` +
        `(ระยะตรงระหว่างปลาย/ฝ่ามือ ${gesture.fingerRatios.map(value =>
            value === null ? "N/A" : value.toFixed(2)
        ).join(", ")}; ระยะด้านข้าง/ฝ่ามือ ${gesture.fingerLateralRatios.map(value =>
            value === null ? "N/A" : value.toFixed(2)
        ).join(", ")}; ค่า lateral แต่ละค่าต้อง < 0.38)`
    );
    lines.push(`  ท่าครบ: ${displayPass(gesture.complete)}`);
    return lines.join("\n");
}

function refreshDebugPanel() {
    const panel = document.getElementById("cosmosDebug");
    if (!panel || panel.hidden) return;
    const snapshot = lastDebugSnapshot || {};
    const gestureLines = snapshot.gestures?.length
        ? snapshot.gestures.map((gesture, index) =>
            formatGestureChecks(
                gesture,
                `มือ${snapshot.handLabels?.[index] || ` ${index + 1}`}`
            )
        ).join("\n")
        : "ไม่พบมือที่ติดตาม";
    const holdSeconds = (snapshot.holdMs || 0) / 1000;
    const maskState = !maskReceived
        ? "ยังไม่ได้รับ mask"
        : `ได้รับ mask ${maskWidth}x${maskHeight}, foreground: ` +
            `${maskHasForeground ? "มี" : "ไม่มี"} (${maskForegroundPixels} pixels), ` +
            `อายุ ${Math.max(0, (performance.now() - lastMaskAt) / 1000).toFixed(2)} วินาที`;
    const errorLines = debugErrors.length
        ? debugErrors.map(item =>
            `[${item.time}] ${item.source}: ${item.message}`
        ).join("\n")
        : "ไม่มี";
    panel.textContent = [
        "COSMOS DEBUG",
        `ขนาดวิดีโอ: ${snapshot.videoSize || "รอข้อมูล"}; aspect ratio: ${snapshot.aspectRatio?.toFixed(3) || "N/A"}`,
        `มือจากโมเดล: ${snapshot.rawHandCount ?? "รอข้อมูล"}; มือที่ติดตาม: ${snapshot.gestures?.length ?? 0}`,
        gestureLines,
        `เวลาค้างท่าครบ: ${holdSeconds.toFixed(2)} / 0.60 วินาที`,
        `สถานะท่าค้าง: ${snapshot.holdingGesture ? "กำลังค้าง" : "ไม่ได้ค้างท่าครบ"}; ` +
            `${snapshot.gestureLatched ? "ถูก trigger แล้ว รอปล่อยท่า" : "ยังไม่ trigger"}`,
        `สถานะพลัง: ${snapshot.powerStatus || (powerOn ? "เปิด" : "ปิด")}`,
        `Face Landmarker: ${snapshot.faceModelReady ? "โหลดแล้ว" : "ไม่พร้อม"}; ` +
            `พบใบหน้า: ${snapshot.faceFound ? "พบ" : "ไม่พบ"}`,
        `Image Segmenter selfie_segmenter: ${segmenterStatus}`,
        `Mask: ${maskState}; segmentation: ${segmentationPending ? "กำลังประมวลผล" : "ว่าง"}`,
        "Errors:",
        errorLines
    ].join("\n");
}

function updateDebug(snapshot) {
    lastDebugSnapshot = snapshot;
    refreshDebugPanel();
}

function initializeAudio() {
    if (!audioContext) {
        const AudioContextConstructor =
            window.AudioContext || window.webkitAudioContext;
        if (AudioContextConstructor) audioContext = new AudioContextConstructor();
    }
    if (audioContext && audioContext.state === "suspended") {
        audioContext.resume().catch(error => {
            reportError("Web Audio resume", error);
            console.error("COSMOS audio could not be resumed:", error);
        });
    }
}

function playPowerSound(opening) {
    if (!audioContext) return;
    if (audioContext.state === "suspended") {
        audioContext.resume().catch(error => {
            reportError("Web Audio resume", error);
            console.error("COSMOS audio could not be resumed:", error);
        });
    }

    const now = audioContext.currentTime;
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    oscillator.type = "sine";
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.18, now + 0.04);

    if (opening) {
        oscillator.frequency.setValueAtTime(220, now);
        oscillator.frequency.exponentialRampToValueAtTime(880, now + 1.2);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.45);
        oscillator.connect(gain);
        gain.connect(audioContext.destination);
        oscillator.start(now);
        oscillator.stop(now + 1.46);

        const bell = audioContext.createOscillator();
        const bellGain = audioContext.createGain();
        bell.type = "sine";
        bell.frequency.setValueAtTime(880, now + 1.2);
        bellGain.gain.setValueAtTime(0.0001, now + 1.2);
        bellGain.gain.exponentialRampToValueAtTime(0.13, now + 1.22);
        bellGain.gain.exponentialRampToValueAtTime(0.0001, now + 2.05);
        bell.connect(bellGain);
        bellGain.connect(audioContext.destination);
        bell.start(now + 1.2);
        bell.stop(now + 2.06);
        return;
    }

    oscillator.frequency.setValueAtTime(600, now);
    oscillator.frequency.exponentialRampToValueAtTime(80, now + 0.6);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.62);
    oscillator.connect(gain);
    gain.connect(audioContext.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.63);
}

function activationProgress(now) {
    if (!transition) return powerOn ? 1 : 0;
    const elapsed = Math.max(0, now - transition.startedAt);
    const amount = Math.min(1, elapsed / transition.duration);
    const value = transition.from +
        (transition.to - transition.from) * amount;
    if (amount >= 1) {
        powerOn = transition.to > 0;
        transition = null;
        if (!powerOn) {
            maskPixels = null;
            maskWidth = 0;
            maskHeight = 0;
            personBounds = null;
            maskDirty = true;
        }
        return powerOn ? 1 : 0;
    }
    return value;
}

function togglePower(now) {
    const current = activationProgress(now);
    powerOn = !powerOn;
    if (powerOn) {
        maskReceived = false;
        maskHasForeground = null;
        maskForegroundPixels = 0;
        lastMaskAt = 0;
    }
    transition = {
        from: current,
        to: powerOn ? 1 : 0,
        startedAt: now,
        duration: powerOn ? 1500 : 600
    };
    playPowerSound(powerOn);
}

function resizeCanvases(width, height) {
    if (width === viewportWidth && height === viewportHeight) return;
    viewportWidth = width;
    viewportHeight = height;
    for (const canvas of [
        outputCanvas, maskCanvas, softMaskCanvas, glowCanvas, bodyCanvas,
        nebulaCanvas, starCanvas
    ]) {
        createCanvas(canvas, width, height);
    }
    const outerSize = Math.max(1, Math.round(height * 0.95));
    const innerSize = Math.max(1, Math.round(height * 0.6));
    createCanvas(outerCircleCanvas, outerSize, outerSize);
    createCanvas(innerCircleCanvas, innerSize, innerSize);
    textureDirty = true;
    circleDirty = true;
    maskDirty = true;
}

function seedVisuals() {
    for (let index = 0; index < STAR_COUNT; index++) {
        const seed = index + 1;
        stars.push({
            x: ((Math.sin(seed * 78.233) * 43758.5453) % 1 + 1) % 1,
            y: ((Math.sin(seed * 39.425) * 96321.9127) % 1 + 1) % 1,
            size: 0.45 + ((seed * 11) % 10) * 0.115,
            phase: ((Math.sin(seed * 12.9898) * 43758.5453) % 1 + 1) % 1,
            speed: 0.00008 + ((seed * 7) % 13) * 0.000012
        });
    }
    for (let index = 0; index < 6; index++) {
        const seed = index + 1;
        nebulae.push({
            x: 0.08 + ((seed * 37) % 83) / 100,
            y: 0.07 + ((seed * 23) % 83) / 100,
            radius: 0.12 + ((seed * 19) % 15) / 100,
            color: nebulaColors[index % nebulaColors.length],
            phase: seed * 1.7
        });
    }
    for (let index = 0; index < DUST_COUNT; index++) {
        const seed = index + 1;
        particles.push({
            x: ((Math.sin(seed * 6.123) * 3462.19) % 1 + 1) % 1,
            y: ((Math.sin(seed * 9.812) * 9712.32) % 1 + 1) % 1,
            size: 0.7 + ((seed * 5) % 8) * 0.15,
            phase: seed * 2.39,
            speed: 0.000006 + ((seed * 3) % 8) * 0.000002
        });
    }
}

function drawStaticTextures() {
    if (!textureDirty) return;
    const nebulaCtx = nebulaCanvas.getContext("2d");
    nebulaCtx.clearRect(0, 0, viewportWidth, viewportHeight);

    for (const nebula of nebulae) {
        const x = nebula.x * viewportWidth;
        const y = nebula.y * viewportHeight;
        const radius = nebula.radius * Math.min(viewportWidth, viewportHeight);
        const gradient = nebulaCtx.createRadialGradient(x, y, 0, x, y, radius);
        gradient.addColorStop(0, `${nebula.color}55`);
        gradient.addColorStop(0.55, `${nebula.color}24`);
        gradient.addColorStop(1, `${nebula.color}00`);
        nebulaCtx.fillStyle = gradient;
        nebulaCtx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
    }

    textureDirty = false;
}

function drawStar(ctx, x, y, outerRadius, innerRadius, points, color) {
    ctx.beginPath();
    for (let point = 0; point < points * 2; point++) {
        const angle = point * Math.PI / points - Math.PI / 2;
        const radius = point % 2 === 0 ? outerRadius : innerRadius;
        const px = x + Math.cos(angle) * radius;
        const py = y + Math.sin(angle) * radius;
        if (point === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
}

function drawCircleTextures() {
    if (!circleDirty) return;
    const outerCtx = outerCircleCanvas.getContext("2d");
    const innerCtx = innerCircleCanvas.getContext("2d");
    const outerRadius = outerCircleCanvas.width / 2;
    const innerRadius = innerCircleCanvas.width / 2;
    outerCtx.clearRect(0, 0, outerCircleCanvas.width, outerCircleCanvas.height);
    innerCtx.clearRect(0, 0, innerCircleCanvas.width, innerCircleCanvas.height);

    outerCtx.translate(outerRadius, outerRadius);
    outerCtx.strokeStyle = "#FFD76A";
    outerCtx.lineWidth = 1.5;
    [0.72, 0.86, 0.99].forEach(scale => {
        outerCtx.beginPath();
        outerCtx.arc(0, 0, outerRadius * scale, 0, Math.PI * 2);
        outerCtx.stroke();
    });
    for (let index = 0; index < 8; index++) {
        const angle = index * Math.PI / 4;
        drawStar(
            outerCtx,
            Math.cos(angle) * outerRadius * 0.92,
            Math.sin(angle) * outerRadius * 0.92,
            Math.max(3, outerRadius * 0.025),
            Math.max(1.4, outerRadius * 0.009),
            8,
            "#FFD76A"
        );
    }
    outerCtx.font = `${Math.max(9, outerRadius * 0.052)}px serif`;
    outerCtx.fillStyle = "#FFD76A";
    outerCtx.textAlign = "center";
    outerCtx.textBaseline = "middle";
    runeGlyphs.forEach((rune, index) => {
        const angle = index * Math.PI * 2 / runeGlyphs.length - Math.PI / 2;
        outerCtx.fillText(
            rune,
            Math.cos(angle) * outerRadius * 0.91,
            Math.sin(angle) * outerRadius * 0.91
        );
    });

    innerCtx.translate(innerRadius, innerRadius);
    innerCtx.strokeStyle = "#8FE9FF";
    innerCtx.lineWidth = 1.5;
    for (let triangle = 0; triangle < 2; triangle++) {
        innerCtx.beginPath();
        for (let point = 0; point <= 3; point++) {
            const angle =
                (point % 3) * Math.PI * 2 / 3 -
                Math.PI / 2 +
                triangle * Math.PI / 3;
            const x = Math.cos(angle) * innerRadius * 0.92;
            const y = Math.sin(angle) * innerRadius * 0.92;
            if (point === 0) innerCtx.moveTo(x, y);
            else innerCtx.lineTo(x, y);
        }
        innerCtx.closePath();
        innerCtx.stroke();
    }
    circleDirty = false;
}

function updateFaceGeometry(faceLandmarks, width, height) {
    if (!Array.isArray(faceLandmarks) || faceLandmarks.length <= 152) {
        faceGeometry = null;
        return;
    }
    const valid = faceLandmarks.filter(point =>
        point && Number.isFinite(point.x) && Number.isFinite(point.y)
    );
    if (!valid.length) {
        faceGeometry = null;
        return;
    }
    const minX = Math.min(...valid.map(point => point.x)) * width;
    const maxX = Math.max(...valid.map(point => point.x)) * width;
    const minY = Math.min(...valid.map(point => point.y)) * height;
    const maxY = Math.max(...valid.map(point => point.y)) * height;
    const eyeIndices = [33, 133, 159, 145, 263, 362, 386, 374];
    const eyePoints = eyeIndices.map(index => faceLandmarks[index]);
    if (eyePoints.some(point => !point)) {
        faceGeometry = null;
        return;
    }
    faceGeometry = {
        centerX: (minX + maxX) / 2,
        headTop: minY,
        width: maxX - minX,
        chinY: faceLandmarks[152].y * height,
        leftEye: {
            x: eyePoints.slice(0, 4).reduce((sum, point) => sum + point.x, 0) *
                width / 4,
            y: eyePoints.slice(0, 4).reduce((sum, point) => sum + point.y, 0) *
                height / 4
        },
        rightEye: {
            x: eyePoints.slice(4).reduce((sum, point) => sum + point.x, 0) *
                width / 4,
            y: eyePoints.slice(4).reduce((sum, point) => sum + point.y, 0) *
                height / 4
        }
    };
}

function rebuildMask(width, height) {
    if (!maskPixels || !maskWidth || !maskHeight) {
        personBounds = null;
        return;
    }
    const sourceCtx = createCanvas(maskSourceCanvas, maskWidth, maskHeight);
    const image = sourceCtx.createImageData(maskWidth, maskHeight);
    let minX = maskWidth;
    let maxX = 0;
    let minY = maskHeight;
    let maxY = 0;
    let hasPerson = false;
    for (let y = 0; y < maskHeight; y++) {
        for (let x = 0; x < maskWidth; x++) {
            if (maskPixels[y * maskWidth + x] <= 0) continue;
            const offset = (y * maskWidth + x) * 4;
            image.data[offset] = 255;
            image.data[offset + 1] = 255;
            image.data[offset + 2] = 255;
            image.data[offset + 3] = 255;
            minX = Math.min(minX, x);
            maxX = Math.max(maxX, x);
            minY = Math.min(minY, y);
            maxY = Math.max(maxY, y);
            hasPerson = true;
        }
    }
    sourceCtx.putImageData(image, 0, 0);
    const maskCtx = maskCanvas.getContext("2d");
    maskCtx.clearRect(0, 0, width, height);
    maskCtx.imageSmoothingEnabled = true;
    maskCtx.drawImage(maskSourceCanvas, 0, 0, width, height);
    const softCtx = softMaskCanvas.getContext("2d");
    softCtx.clearRect(0, 0, width, height);
    softCtx.save();
    softCtx.filter = "blur(4px)";
    softCtx.drawImage(maskCanvas, 0, 0);
    softCtx.restore();

    const glowCtx = glowCanvas.getContext("2d");
    glowCtx.clearRect(0, 0, width, height);
    const outputCtx = outputCanvas.getContext("2d");
    outputCtx.clearRect(0, 0, width, height);
    outputCtx.fillStyle = "#B9A4FF";
    outputCtx.fillRect(0, 0, width, height);
    outputCtx.globalCompositeOperation = "destination-in";
    outputCtx.drawImage(maskCanvas, 0, 0);
    outputCtx.globalCompositeOperation = "source-over";
    glowCtx.clearRect(0, 0, width, height);
    glowCtx.save();
    glowCtx.filter = "blur(35px)";
    glowCtx.drawImage(outputCanvas, 0, 0);
    glowCtx.restore();

    personBounds = hasPerson
        ? {
            x: (minX + maxX) / 2,
            y: (minY + maxY) / 2,
            width: maxX - minX,
            height: maxY - minY
        }
        : null;
    maskDirty = false;
}

function requestSegmentation(video, now) {
    if (
        !segmenter ||
        !powerOn ||
        segmentationPending ||
        now - lastSegmentationAt < 160
    ) return;
    segmentationPending = true;
    lastSegmentationAt = now;
    const generation = segmentationGeneration;
    try {
        segmenter.segmentForVideo(video, now, result => {
            const categoryMask = result?.categoryMask;
            if (!categoryMask) {
                if (generation === segmentationGeneration) {
                    segmentationPending = false;
                }
                reportError(
                    "Image Segmenter",
                    "segmentForVideo returned no category mask"
                );
                return;
            }
            try {
                if (generation === segmentationGeneration && powerOn) {
                    maskPixels = new Uint8Array(categoryMask.getAsUint8Array());
                    maskWidth = categoryMask.width;
                    maskHeight = categoryMask.height;
                    maskReceived = true;
                    lastMaskAt = performance.now();
                    maskForegroundPixels = 0;
                    for (const pixel of maskPixels) {
                        if (pixel > 0) maskForegroundPixels++;
                    }
                    maskHasForeground = maskForegroundPixels > 0;
                    maskDirty = true;
                }
            } catch (error) {
                if (generation === segmentationGeneration) {
                    maskPixels = null;
                    personBounds = null;
                }
                reportError("Image Segmenter mask processing", error);
                console.error("COSMOS person segmentation mask failed:", error);
            } finally {
                if (generation === segmentationGeneration) {
                    segmentationPending = false;
                }
                if (typeof categoryMask.close === "function") {
                    try {
                        categoryMask.close();
                    } catch (error) {
                        reportError("Image Segmenter mask cleanup", error);
                    }
                }
            }
        });
    } catch (error) {
        segmentationPending = false;
        maskPixels = null;
        personBounds = null;
        reportError("Image Segmenter segmentForVideo", error);
        console.error("COSMOS person segmentation failed:", error);
    }
}

function drawMagicCircle(ctx, now, x, y, alpha, scale) {
    if (!alpha || !faceGeometry) return;
    drawCircleTextures();
    const outerSize = outerCircleCanvas.width * scale;
    const innerSize = innerCircleCanvas.width * scale;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.globalCompositeOperation = "lighter";
    ctx.translate(x, y);
    ctx.rotate(now * Math.PI * 2 / 24000);
    ctx.drawImage(
        outerCircleCanvas,
        -outerSize / 2,
        -outerSize / 2,
        outerSize,
        outerSize
    );
    ctx.restore();

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.globalCompositeOperation = "lighter";
    ctx.translate(x, y);
    ctx.rotate(-now * Math.PI * 2 / 12000);
    ctx.drawImage(
        innerCircleCanvas,
        -innerSize / 2,
        -innerSize / 2,
        innerSize,
        innerSize
    );
    ctx.restore();
}

function drawCosmosTexture(video, now, width, height) {
    drawStaticTextures();
    const starCtx = starCanvas.getContext("2d");
    starCtx.clearRect(0, 0, width, height);
    const drift = (now * 0.006) % width;
    for (const star of stars) {
        const alpha = 0.22 +
            0.78 * (0.5 + 0.5 * Math.sin(now * star.speed + star.phase * 8));
        const x = (star.x * width - drift + width) % width;
        const y = star.y * height;
        starCtx.fillStyle = `rgba(255,255,255,${alpha})`;
        starCtx.beginPath();
        starCtx.arc(x, y, star.size, 0, Math.PI * 2);
        starCtx.fill();
    }

    const bodyCtx = bodyCanvas.getContext("2d");
    bodyCtx.clearRect(0, 0, width, height);
    const background = bodyCtx.createLinearGradient(0, 0, 0, height);
    background.addColorStop(0, "#1B0B4A");
    background.addColorStop(0.5, "#0B2F6B");
    background.addColorStop(1, "#043B46");
    bodyCtx.fillStyle = background;
    bodyCtx.fillRect(0, 0, width, height);

    bodyCtx.save();
    bodyCtx.globalCompositeOperation = "screen";
    bodyCtx.globalAlpha = 0.9;
    bodyCtx.drawImage(
        nebulaCanvas,
        Math.sin(now * 0.00008) * 4,
        Math.cos(now * 0.00006) * 4
    );
    bodyCtx.restore();

    bodyCtx.globalAlpha = 0.86;
    bodyCtx.drawImage(starCanvas, 0, 0);
    bodyCtx.globalAlpha = 1;

    bodyCtx.save();
    bodyCtx.globalAlpha = 0.15;
    bodyCtx.drawImage(video, 0, 0, width, height);
    bodyCtx.restore();
    bodyCtx.globalCompositeOperation = "destination-in";
    bodyCtx.drawImage(softMaskCanvas, 0, 0);
    bodyCtx.globalCompositeOperation = "source-over";
}

function drawEyes(ctx, geometry, alpha, now) {
    const pulse = 0.8 + 0.2 * Math.sin(now * 0.004);
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = alpha * pulse;
    ctx.shadowColor = "#CFF6FF";
    ctx.shadowBlur = 18;
    ctx.fillStyle = "#CFF6FF";
    for (const eye of [geometry.leftEye, geometry.rightEye]) {
        ctx.beginPath();
        ctx.ellipse(eye.x, eye.y, geometry.width * 0.065, geometry.width * 0.025, 0, 0, Math.PI * 2);
        ctx.fill();
    }
    ctx.restore();
}

function drawChestStar(ctx, geometry, alpha, now) {
    const size = geometry.width * 0.25;
    const pulse = 0.78 + 0.22 * Math.sin(now * Math.PI / 1000);
    ctx.save();
    ctx.globalAlpha = alpha * pulse;
    ctx.globalCompositeOperation = "lighter";
    ctx.shadowColor = "#FFD76A";
    ctx.shadowBlur = 20;
    drawStar(
        ctx,
        geometry.centerX,
        geometry.chinY + geometry.width * 1.4,
        size,
        size * 0.23,
        8,
        "#FFF5C4"
    );
    ctx.restore();
}

function drawCrown(ctx, geometry, alpha, now) {
    const width = geometry.width;
    const centerX = geometry.centerX;
    const floatY = Math.sin(now * Math.PI / 1800) * width * 0.025;
    const crownY = geometry.headTop - width * 0.14 + floatY;
    const gradient = ctx.createLinearGradient(
        centerX,
        crownY - width * 0.24,
        centerX,
        crownY + width * 0.08
    );
    gradient.addColorStop(0, "#FFFFFF");
    gradient.addColorStop(0.48, "#FFF5C4");
    gradient.addColorStop(1, "#FFD76A");
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.globalCompositeOperation = "lighter";
    ctx.shadowColor = "#FFD76A";
    ctx.shadowBlur = 16;
    ctx.strokeStyle = gradient;
    ctx.fillStyle = gradient;
    ctx.lineWidth = Math.max(2, width * 0.025);
    for (let index = 0; index < 7; index++) {
        const fraction = (index - 3) / 3;
        const x = centerX + fraction * width * 0.23;
        const baseY = crownY + Math.abs(fraction) * width * 0.055;
        const tipY = crownY - width * (0.12 + (1 - Math.abs(fraction)) * 0.2);
        ctx.beginPath();
        ctx.moveTo(x - width * 0.018, baseY);
        ctx.lineTo(x, tipY);
        ctx.lineTo(x + width * 0.018, baseY);
        ctx.closePath();
        ctx.fill();
    }
    ctx.beginPath();
    ctx.moveTo(centerX - width * 0.25, crownY + width * 0.06);
    ctx.quadraticCurveTo(centerX, crownY + width * 0.11, centerX + width * 0.25, crownY + width * 0.06);
    ctx.stroke();
    ctx.restore();
}

function drawDust(ctx, now, alpha, width, height) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (const particle of particles) {
        const x = (particle.x * width - now * particle.speed * width + width) % width;
        const y = particle.y * height;
        const opacity = (0.25 + 0.5 * (0.5 + 0.5 * Math.sin(now * 0.002 + particle.phase))) * alpha;
        ctx.fillStyle = `rgba(207,246,255,${opacity})`;
        ctx.beginPath();
        ctx.arc(x, y, particle.size, 0, Math.PI * 2);
        ctx.fill();
    }
    ctx.restore();
}

function drawActivationWave(ctx, geometry, now, alpha, openingStartedAt) {
    const elapsed = now - openingStartedAt;
    if (elapsed < 1200 || elapsed > 1500) return;
    const progress = (elapsed - 1200) / 300;
    const radius = progress * geometry.width * 1.4;
    ctx.save();
    ctx.globalAlpha = alpha * (1 - progress);
    ctx.globalCompositeOperation = "lighter";
    ctx.strokeStyle = "#CFF6FF";
    ctx.lineWidth = Math.max(1, geometry.width * 0.012);
    ctx.beginPath();
    ctx.arc(
        geometry.centerX,
        geometry.chinY + geometry.width * 1.4,
        radius,
        0,
        Math.PI * 2
    );
    ctx.stroke();
    ctx.restore();
}

async function initialize() {
    showDebug();
    initializeAudio();
    if (segmenter) return;
    if (initialization) return initialization;
    segmenterStatus = "กำลังโหลด";
    refreshDebugPanel();
    initialization = (async () => {
        const vision = await FilesetResolver.forVisionTasks(wasmPath);
        segmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: segmenterModel,
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            outputCategoryMask: true,
            outputConfidenceMasks: false
        });
        segmenterStatus = "โหลดสำเร็จ";
        refreshDebugPanel();
    })();
    try {
        await initialization;
    } catch (error) {
        segmenterStatus = "โหลดไม่สำเร็จ";
        reportError("Image Segmenter initialization", error);
        throw error;
    }
}

function render({
    video,
    ctx,
    canvas,
    hands,
    handLabels,
    rawHandCount,
    faceLandmarks,
    faceModelReady,
    faceError,
    now
}) {
    const aspectRatio = canvas.height > 0
        ? canvas.width / canvas.height
        : 1;
    const gestureResults = Array.isArray(hands)
        ? hands.map(landmarks =>
            inspectCosmosGesture(landmarks, aspectRatio)
        )
        : [];
    const holdingGesture = gestureResults.some(gesture => gesture.complete);
    if (!holdingGesture) {
        gestureStartedAt = 0;
        gestureLatched = false;
    } else if (!gestureLatched) {
        if (!gestureStartedAt) gestureStartedAt = now;
        if (now - gestureStartedAt >= 600) {
            gestureLatched = true;
            togglePower(now);
        }
    }

    const amount = activationProgress(now);
    const holdMs = gestureStartedAt
        ? Math.max(0, now - gestureStartedAt)
        : 0;
    const powerStatus = transition
        ? `${transition.to ? "กำลังเปิด" : "กำลังปิด"} ` +
            `(${Math.min(transition.duration, Math.max(0, now - transition.startedAt))} / ${transition.duration} ms)`
        : powerOn ? "เปิด" : "ปิด";
    if (faceError) reportError("Face Landmarker", faceError);
    updateDebug({
        gestures: gestureResults,
        handLabels,
        rawHandCount,
        videoSize: `${canvas.width}x${canvas.height}`,
        aspectRatio,
        holdingGesture,
        gestureLatched,
        holdMs,
        powerStatus,
        faceModelReady: Boolean(faceModelReady),
        faceFound: Boolean(faceLandmarks)
    });
    if (amount <= 0) {
        video.style.visibility = "visible";
        return "inactive";
    }
    if (!faceLandmarks || !segmenter) {
        video.style.visibility = "visible";
        return "face-missing";
    }

    resizeCanvases(canvas.width, canvas.height);
    updateFaceGeometry(faceLandmarks, canvas.width, canvas.height);
    if (!faceGeometry) {
        video.style.visibility = "visible";
        return "face-missing";
    }

    requestSegmentation(video, now);
    if (maskDirty) rebuildMask(canvas.width, canvas.height);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = `rgba(0,0,0,${0.65 * amount})`;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const chestX = faceGeometry.centerX;
    const chestY = faceGeometry.chinY + faceGeometry.width * 1.4;
    const circleScale = transition && transition.to > 0
        ? Math.min(1, Math.max(0, (now - transition.startedAt) / 500))
        : amount;
    drawMagicCircle(ctx, now, chestX, chestY, amount, circleScale);

    if (personBounds && maskPixels) {
        drawCosmosTexture(video, now, canvas.width, canvas.height);
        ctx.save();
        ctx.globalAlpha = amount;
        if (transition && transition.to > 0) {
            const elapsed = now - transition.startedAt;
            if (elapsed < 500) {
                ctx.restore();
                drawDust(ctx, now, amount, canvas.width, canvas.height);
                video.style.visibility = "hidden";
                return "active";
            }
            const reveal = Math.min(1, (elapsed - 500) / 700);
            ctx.beginPath();
            ctx.rect(
                0,
                canvas.height * (1 - reveal),
                canvas.width,
                canvas.height * reveal
            );
            ctx.clip();
        } else if (transition && transition.to === 0) {
            ctx.globalAlpha *= amount;
        }
        ctx.drawImage(glowCanvas, 0, 0);
        ctx.drawImage(bodyCanvas, 0, 0);
        ctx.restore();
    }

    let ornamentAlpha = amount;
    if (transition && transition.to > 0) {
        ornamentAlpha *= Math.max(0, Math.min(1, (now - transition.startedAt - 1200) / 300));
    }
    drawEyes(ctx, faceGeometry, amount, now);
    drawCrown(ctx, faceGeometry, ornamentAlpha, now);
    drawChestStar(ctx, faceGeometry, ornamentAlpha, now);
    if (transition && transition.to > 0) {
        drawActivationWave(ctx, faceGeometry, now, amount, transition.startedAt);
    }
    drawDust(ctx, now, amount, canvas.width, canvas.height);
    video.style.visibility = "hidden";
    return "active";
}

function clear() {
    segmentationGeneration++;
    segmentationPending = false;
    maskPixels = null;
    maskWidth = 0;
    maskHeight = 0;
    personBounds = null;
    faceGeometry = null;
    maskDirty = true;
    gestureStartedAt = 0;
    gestureLatched = false;
    powerOn = false;
    transition = null;
    lastSegmentationAt = 0;
    maskReceived = false;
    maskHasForeground = null;
    maskForegroundPixels = 0;
    lastMaskAt = 0;
    updateDebug({
        gestures: [],
        handLabels: [],
        rawHandCount: 0,
        videoSize: null,
        aspectRatio: null,
        holdingGesture: false,
        gestureLatched: false,
        holdMs: 0,
        powerStatus: "ปิด",
        faceModelReady: false,
        faceFound: false
    });
}

seedVisuals();

export const CosmosMode = Object.freeze({
    initialize,
    render,
    clear,
    hideDebug,
    reportError
});
