import {
    ImageSegmenter,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const segmenterModel =
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";
const wasmPath =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const outputCanvas = document.createElement("canvas");
const particles = [];

let segmenter = null;
let initialization = null;
let segmentationReady = false;
let segmentationPending = false;
let lastSegmentationAt = 0;
let maskPixels = null;
let maskWidth = 0;
let maskHeight = 0;
let personBounds = null;
let gestureActive = false;
let segmentationGeneration = 0;
let silhouetteDirty = true;
let smoothedPersonBounds = null;

for (let index = 0; index < 36; index++) {
    const seed = index + 1;
    const rawPhase = (Math.sin(seed * 12.9898) * 43758.5453) % 1;
    particles.push({
        seed,
        phase: rawPhase < 0 ? rawPhase + 1 : rawPhase,
        speed: 0.000025 + ((seed * 7) % 9) * 0.0000025,
        size: 0.6 + ((seed * 13) % 7) * 0.16
    });
}

function distance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

function isFingerExtended(landmarks, tipIndex, pipIndex) {
    return distance(landmarks[tipIndex], landmarks[0]) >
        distance(landmarks[pipIndex], landmarks[0]) * 1.08;
}

function isBuddhaGesture(landmarks) {
    if (!Array.isArray(landmarks) || landmarks.length < 21) return false;

    const fourFingersExtended =
        [8, 12, 16, 20].every(tip =>
            isFingerExtended(landmarks, tip, tip - 2)
        );
    const palmCenter = {
        x: (landmarks[0].x + landmarks[5].x + landmarks[9].x +
            landmarks[13].x + landmarks[17].x) / 5,
        y: (landmarks[0].y + landmarks[5].y + landmarks[9].y +
            landmarks[13].y + landmarks[17].y) / 5
    };
    const palmWidth = distance(landmarks[5], landmarks[17]);
    const thumbFolded =
        palmWidth > 0 &&
        distance(landmarks[4], palmCenter) < palmWidth * 0.72;

    return fourFingersExtended && thumbFolded;
}

async function initialize() {
    if (segmenter) return;
    if (initialization) return initialization;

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
        segmentationReady = true;
    })();

    try {
        await initialization;
    } catch (error) {
        initialization = null;
        throw error;
    }
}

function requestSegmentation(video, now) {
    if (
        !segmentationReady ||
        !segmenter ||
        segmentationPending ||
        now - lastSegmentationAt < 160
    ) return;

    lastSegmentationAt = now;
    segmentationPending = true;
    const generation = segmentationGeneration;
    try {
        segmenter.segmentForVideo(video, now, result => {
            const categoryMask = result?.categoryMask;
            if (!categoryMask) {
                if (generation === segmentationGeneration) {
                    segmentationPending = false;
                }
                return;
            }

            try {
                if (generation === segmentationGeneration && gestureActive) {
                    maskPixels = new Uint8Array(categoryMask.getAsUint8Array());
                    maskWidth = categoryMask.width;
                    maskHeight = categoryMask.height;
                    silhouetteDirty = true;
                }
            } catch (error) {
                if (generation === segmentationGeneration) {
                    maskPixels = null;
                    personBounds = null;
                }
                console.error("BUDDHA person segmentation mask failed:", error);
            } finally {
                if (generation === segmentationGeneration) {
                    segmentationPending = false;
                }
                if (typeof categoryMask.close === "function") {
                    categoryMask.close();
                }
            }
        });
    } catch (error) {
        segmentationPending = false;
        maskPixels = null;
        personBounds = null;
        console.error("BUDDHA person segmentation failed:", error);
    }
}

function drawPerson(video, canvas) {
    if (
        !maskPixels ||
        !maskWidth ||
        !maskHeight ||
        !canvas.width ||
        !canvas.height
    ) return false;

    if (
        outputCanvas.width !== canvas.width ||
        outputCanvas.height !== canvas.height
    ) {
        outputCanvas.width = canvas.width;
        outputCanvas.height = canvas.height;
    }
    const outputCtx = outputCanvas.getContext("2d");
    if (silhouetteDirty) {
        const output = outputCtx.createImageData(canvas.width, canvas.height);
        buildBlackSilhouette(output, canvas);
        outputCtx.putImageData(output, 0, 0);
        silhouetteDirty = false;
    }

    return personBounds !== null;
}

function buildBlackSilhouette(output, canvas) {
    let minX = canvas.width;
    let maxX = 0;
    let minY = canvas.height;
    let maxY = 0;
    let hasPerson = false;

    for (let y = 0; y < canvas.height; y++) {
        const maskY = Math.min(
            maskHeight - 1,
            Math.floor(y * maskHeight / canvas.height)
        );
        for (let x = 0; x < canvas.width; x++) {
            const maskX = Math.min(
                maskWidth - 1,
                Math.floor(x * maskWidth / canvas.width)
            );
            if (maskPixels[maskY * maskWidth + maskX] <= 0) continue;
            const offset = (y * canvas.width + x) * 4;
            const edge =
                y === 0 ||
                x === 0 ||
                y === canvas.height - 1 ||
                x === canvas.width - 1 ||
                maskPixels[Math.max(0, maskY - 1) * maskWidth + maskX] <= 0 ||
                maskPixels[Math.min(maskHeight - 1, maskY + 1) * maskWidth + maskX] <= 0 ||
                maskPixels[maskY * maskWidth + Math.max(0, maskX - 1)] <= 0 ||
                maskPixels[maskY * maskWidth + Math.min(maskWidth - 1, maskX + 1)] <= 0;

            output.data[offset] = edge ? 255 : 2;
            output.data[offset + 1] = edge ? 206 : 2;
            output.data[offset + 2] = edge ? 74 : 2;
            output.data[offset + 3] = 255;
            minX = Math.min(minX, x);
            maxX = Math.max(maxX, x);
            minY = Math.min(minY, y);
            maxY = Math.max(maxY, y);
            hasPerson = true;
        }
    }

    if (!hasPerson) {
        personBounds = null;
        smoothedPersonBounds = null;
        return;
    }

    const rawBounds = {
        x: (minX + maxX) / 2,
        y: (minY + maxY) / 2,
        width: maxX - minX,
        height: maxY - minY
    };
    if (!smoothedPersonBounds) {
        smoothedPersonBounds = rawBounds;
    } else {
        smoothedPersonBounds.x += (rawBounds.x - smoothedPersonBounds.x) * 0.38;
        smoothedPersonBounds.y += (rawBounds.y - smoothedPersonBounds.y) * 0.38;
        smoothedPersonBounds.width += (rawBounds.width - smoothedPersonBounds.width) * 0.38;
        smoothedPersonBounds.height += (rawBounds.height - smoothedPersonBounds.height) * 0.38;
    }
    personBounds = smoothedPersonBounds;
}

function drawHalo(ctx, now) {
    if (!personBounds) return;

    const x = personBounds.x;
    const y = personBounds.y - personBounds.height * 0.42;
    const radius = Math.max(
        personBounds.width * 0.22,
        personBounds.height * 0.19
    );
    const pulse = 0.84 + Math.sin(now * 0.00115) * 0.16;
    const rotation = now * 0.00009;

    ctx.save();
    ctx.translate(x, y);
    ctx.globalCompositeOperation = "lighter";

    for (let ring = 0; ring < 5; ring++) {
        const ringRadius = radius * (0.72 + ring * 0.115);
        ctx.strokeStyle = ring % 2 === 0
            ? `rgba(255,220,118,${0.42 * pulse})`
            : `rgba(196,139,31,${0.31 * pulse})`;
        ctx.lineWidth = ring === 0 ? 2.2 : 1;
        ctx.setLineDash(ring === 3 ? [radius * 0.045, radius * 0.026] : []);
        ctx.beginPath();
        ctx.arc(0, 0, ringRadius, 0, Math.PI * 2);
        ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.save();
    ctx.rotate(rotation);
    ctx.strokeStyle = `rgba(255,196,54,${0.56 * pulse})`;
    ctx.lineWidth = 1.2;
    for (let ray = 0; ray < 32; ray++) {
        const angle = ray * Math.PI / 16;
        const inner = radius * (ray % 3 === 0 ? 0.92 : 1.02);
        const outer = radius * (ray % 3 === 0 ? 1.48 : 1.28);
        ctx.beginPath();
        ctx.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
        ctx.lineTo(Math.cos(angle) * outer, Math.sin(angle) * outer);
        ctx.stroke();
    }
    ctx.restore();

    ctx.save();
    ctx.rotate(-rotation * 1.8);
    ctx.beginPath();
    for (let point = 0; point <= 12; point++) {
        const angle = point * Math.PI * 2 / 12;
        const r = point % 2 === 0 ? radius * 0.82 : radius * 0.62;
        const px = Math.cos(angle) * r;
        const py = Math.sin(angle) * r;
        if (point === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = `rgba(255,231,150,${0.48 * pulse})`;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    const runes = ["ᚠ", "ᚱ", "ᛟ", "ᚨ", "ᛉ", "ᚾ", "ᛇ", "ᚲ", "ᛏ", "ᛒ", "ᛞ", "ᛊ"];
    ctx.rotate(rotation * 0.25);
    ctx.font = `${Math.max(11, radius * 0.09)}px serif`;
    ctx.fillStyle = `rgba(255,226,126,${0.78 * pulse})`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    runes.forEach((rune, index) => {
        const angle = index * Math.PI * 2 / runes.length;
        ctx.fillText(
            rune,
            Math.cos(angle) * radius * 1.1,
            Math.sin(angle) * radius * 1.1
        );
    });
    ctx.restore();
}

function drawMagicCircle(ctx, now) {
    if (!personBounds) return;

    const centerX = personBounds.x;
    const centerY = personBounds.y + personBounds.height * 0.04;
    const radius = Math.max(
        personBounds.width * 0.46,
        personBounds.height * 0.5
    );
    const pulse = 0.72 + Math.sin(now * 0.00072) * 0.18;
    const clockwise = now * 0.000055;
    const counterclockwise = now * -0.000038;

    ctx.save();
    ctx.translate(centerX, centerY);
    ctx.globalCompositeOperation = "lighter";

    ctx.save();
    ctx.rotate(clockwise);
    for (let ring = 0; ring < 7; ring++) {
        const ringRadius = radius * (0.58 + ring * 0.065);
        ctx.strokeStyle = ring % 3 === 0
            ? `rgba(255,231,142,${0.42 * pulse})`
            : ring % 2 === 0
                ? `rgba(235,174,48,${0.34 * pulse})`
                : `rgba(153,102,20,${0.28 * pulse})`;
        ctx.lineWidth = ring === 0 ? 2 : ring === 6 ? 1.4 : 0.8;
        ctx.setLineDash(ring === 4 ? [radius * 0.022, radius * 0.018] : []);
        ctx.beginPath();
        ctx.arc(0, 0, ringRadius, 0, Math.PI * 2);
        ctx.stroke();
    }
    ctx.setLineDash([]);

    for (let ray = 0; ray < 48; ray++) {
        const angle = ray * Math.PI / 24;
        const inner = radius * (ray % 6 === 0 ? 0.54 : 0.78);
        const outer = radius * (ray % 6 === 0 ? 1.12 : 0.98);
        ctx.strokeStyle = ray % 6 === 0
            ? `rgba(255,220,105,${0.48 * pulse})`
            : `rgba(194,137,31,${0.22 * pulse})`;
        ctx.lineWidth = ray % 6 === 0 ? 1.4 : 0.7;
        ctx.beginPath();
        ctx.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
        ctx.lineTo(Math.cos(angle) * outer, Math.sin(angle) * outer);
        ctx.stroke();
    }
    ctx.restore();

    ctx.save();
    ctx.rotate(counterclockwise);
    for (let sides = 3; sides <= 9; sides += 3) {
        ctx.beginPath();
        for (let point = 0; point <= sides; point++) {
            const angle = point * Math.PI * 2 / sides + (sides === 6 ? 0.18 : 0);
            const ringRadius = radius * (sides === 3 ? 0.72 : sides === 6 ? 0.88 : 0.64);
            const px = Math.cos(angle) * ringRadius;
            const py = Math.sin(angle) * ringRadius;
            if (point === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.strokeStyle = `rgba(255,203,73,${0.42 * pulse})`;
        ctx.lineWidth = 1;
        ctx.stroke();
    }
    ctx.restore();

    ctx.save();
    ctx.rotate(counterclockwise * 1.5);
    const runes = ["ᚠ", "ᚱ", "ᛟ", "ᚨ", "ᛉ", "ᚾ", "ᛇ", "ᚲ", "ᛏ", "ᛒ", "ᛞ", "ᛊ"];
    ctx.font = `${Math.max(10, radius * 0.045)}px serif`;
    ctx.fillStyle = `rgba(255,224,128,${0.72 * pulse})`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    runes.forEach((rune, index) => {
        const angle = index * Math.PI * 2 / runes.length;
        ctx.fillText(
            rune,
            Math.cos(angle) * radius * 0.99,
            Math.sin(angle) * radius * 0.99
        );
    });
    ctx.restore();

    ctx.restore();
}

function drawGoldenAura(ctx, now) {
    if (!personBounds) return;

    const x = personBounds.x;
    const y = personBounds.y;
    const halfWidth = personBounds.width * 0.5;
    const halfHeight = personBounds.height * 0.56;
    const pulse = 0.6 + Math.sin(now * 0.001) * 0.16;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineWidth = 1;
    for (let ring = 0; ring < 4; ring++) {
        ctx.strokeStyle = `rgba(255,196,48,${(0.13 - ring * 0.018) * pulse})`;
        ctx.beginPath();
        ctx.ellipse(
            x,
            y,
            halfWidth + 12 + ring * 8,
            halfHeight + 10 + ring * 7,
            0,
            0,
            Math.PI * 2
        );
        ctx.stroke();
    }

    for (let index = 0; index < particles.length; index++) {
        const particle = particles[index];
        const phase = (
            particle.phase +
            now * particle.speed +
            index * 0.013
        ) % 1;
        const angle = particle.phase * Math.PI * 2 +
            now * 0.00012 * (index % 2 === 0 ? 1 : -1);
        const orbitX = halfWidth * (0.58 + particle.phase * 0.38);
        const orbitY = halfHeight * (0.66 + ((index * 5) % 8) * 0.04);
        const drift = phase * halfHeight * 0.7;
        const px = x + Math.cos(angle) * orbitX;
        const py = y - drift + Math.sin(angle) * orbitY * 0.55;
        const alpha = 0.35 + Math.sin(now * 0.002 + particle.seed) * 0.25;

        ctx.fillStyle = `rgba(255,205,82,${Math.max(0.12, alpha)})`;
        ctx.beginPath();
        ctx.arc(px, py, particle.size, 0, Math.PI * 2);
        ctx.fill();

        if (index % 9 === 0) {
            ctx.strokeStyle = `rgba(255,233,158,${alpha * 0.7})`;
            ctx.beginPath();
            ctx.moveTo(px - 3.5, py);
            ctx.lineTo(px + 3.5, py);
            ctx.moveTo(px, py - 3.5);
            ctx.lineTo(px, py + 3.5);
            ctx.stroke();
        }
    }
    ctx.restore();
}

function clear() {
    segmentationGeneration++;
    gestureActive = false;
    segmentationPending = false;
    maskPixels = null;
    personBounds = null;
    smoothedPersonBounds = null;
    silhouetteDirty = true;
    lastSegmentationAt = 0;
}

function render({ video, ctx, canvas, hands, now }) {
    gestureActive = Array.isArray(hands) && hands.some(isBuddhaGesture);
    if (!gestureActive) {
        clear();
        video.style.visibility = "visible";
        return false;
    }

    requestSegmentation(video, now);
    if (!maskPixels || !drawPerson(video, canvas)) {
        video.style.visibility = "visible";
        return false;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawMagicCircle(ctx, now);
    drawHalo(ctx, now);
    drawGoldenAura(ctx, now);
    ctx.drawImage(outputCanvas, 0, 0);
    video.style.visibility = "hidden";
    return true;
}

export const BuddhaMode = Object.freeze({ initialize, render, clear });
