"use client";
import { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import Draggable from "react-draggable";
import { Button } from "./components/Button";

function FlyingCrop({ item, onLanded }) {
  const ref = useRef(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    Object.assign(el.style, {
      transition: "none",
      left: `${item.startRect.left}px`,
      top: `${item.startRect.top}px`,
      width: `${item.startRect.width}px`,
      height: `${item.startRect.height}px`,
    });

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        Object.assign(el.style, {
          transition: "left 0.6s cubic-bezier(0.4, 0, 0.2, 1), top 0.6s cubic-bezier(0.4, 0, 0.2, 1), width 0.6s cubic-bezier(0.4, 0, 0.2, 1), height 0.6s cubic-bezier(0.4, 0, 0.2, 1)",
          left: `${item.target.left}px`,
          top: `${item.target.top}px`,
          width: "96px",
          height: "96px",
        });
      });
    });

    el.addEventListener("transitionend", onLanded, { once: true });
    return () => el.removeEventListener("transitionend", onLanded);
  }, []);

  return (
    <img
      ref={ref}
      src={item.src}
      alt={item.label}
      style={{
        position: "fixed",
        objectFit: "cover",
        borderRadius: "8px",
        zIndex: 50,
        pointerEvents: "none",
      }}
    />
  );
}

function DraggableCrop({ crop }) {
  const nodeRef = useRef(null);
  return (
    <Draggable nodeRef={nodeRef}>
      <img
        ref={nodeRef}
        src={crop.src}
        alt={crop.label}
        title={crop.label}
        draggable={false}
        style={{
          position: "fixed",
          left: crop.target.left,
          top: crop.target.top,
          width: 96,
          height: 96,
          objectFit: "cover",
          borderRadius: 8,
          zIndex: 10,
          cursor: "grab",
        }}
      />
    </Draggable>
  );
}

export default function ObjectDetector() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [model, setModel] = useState(null);
  const [showPerson, setShowPerson] = useState(true);
  const predictionsRef = useRef([]);
  const lastDetectedRef = useRef([]);
  const [crops, setCrops] = useState([]);
  const [flying, setFlying] = useState([]);
  const [capturedLabels, setCapturedLabels] = useState([]);

  useEffect(() => {
    async function init() {
      await tf.ready();
      const loadedModel = await cocoSsd.load();
      setModel(loadedModel);
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      videoRef.current.srcObject = stream;
    }
    init();
  }, []);

  useEffect(() => {
    if (!model) return;
    let animationFrameId;

    async function detectFrame() {
      if (videoRef.current?.readyState === 4) {
        const predictions = await model.detect(videoRef.current);
        const filtered = showPerson ? predictions : predictions.filter((p) => p.class !== "person");
        predictionsRef.current = filtered;
        if (filtered.length > 0) lastDetectedRef.current = filtered;
        drawPredictions(filtered);
      }
      animationFrameId = requestAnimationFrame(detectFrame);
    }

    function drawPredictions(predictions) {
      const ctx = canvasRef.current.getContext("2d");
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      ctx.font = "16px Arial";
      predictions.forEach((p) => {
        ctx.strokeStyle = "#274be8";
        ctx.lineWidth = 2;
        ctx.strokeRect(...p.bbox);
        ctx.fillStyle = "#274be8";
        ctx.fillText(`${p.class} (${Math.round(p.score * 100)}%)`, p.bbox[0], p.bbox[1] - 5);
      });
    }

    detectFrame();
    return () => cancelAnimationFrame(animationFrameId);
  }, [model, showPerson]);

  const togglePerson = () => setShowPerson((prev) => !prev);

  const captureCrop = () => {
    const best = predictionsRef.current[0] ?? lastDetectedRef.current[0];
    if (!best) return;

    const [x, y, w, h] = best.bbox;
    const videoRect = videoRef.current.getBoundingClientRect();
    const scaleX = videoRect.width / (videoRef.current.videoWidth || 640);
    const scaleY = videoRect.height / (videoRef.current.videoHeight || 480);

    const startRect = {
      left: videoRect.left + x * scaleX,
      top: videoRect.top + y * scaleY,
      width: w * scaleX,
      height: h * scaleY,
    };

    const margin = 16;
    const targetLeft = margin + Math.random() * (window.innerWidth - 96 - margin * 2);
    const targetTop = margin + Math.random() * (window.innerHeight - 96 - margin * 2);

    const offscreen = document.createElement("canvas");
    offscreen.width = w;
    offscreen.height = h;
    offscreen.getContext("2d").drawImage(videoRef.current, x, y, w, h, 0, 0, w, h);
    const src = offscreen.toDataURL("image/png");

    const id = Date.now();
    setCapturedLabels((prev) => [...prev, best.class]);
    setFlying((prev) => [
      ...prev,
      { id, src, label: best.class, startRect, target: { left: targetLeft, top: targetTop } },
    ]);
  };

  return (
    <div className="flex-1 flex items-center justify-center relative overflow-hidden">
      {crops.map((crop) => (
        <DraggableCrop key={crop.id} crop={crop} />
      ))}
      {flying.map((item) => (
        <FlyingCrop
          key={item.id}
          item={item}
          onLanded={() => {
            setCrops((prev) => [...prev, item]);
            setFlying((prev) => prev.filter((f) => f.id !== item.id));
          }}
        />
      ))}
      <div style={{ position: "relative", width: 600, height: 400, overflow: "hidden", borderRadius: "8px", }}>
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{ width: 600, height: 400, objectFit: "cover", display: "block" }}
        />
        <canvas
          ref={canvasRef}
          width={640}
          height={480}
          style={{ position: "absolute", top: 0, left: 0, width: 400, height: 400 }}
        />
      </div>
      <div style={{ position: "fixed", bottom: 32, left: "50%", transform: "translateX(-50%)", display: "flex", gap: 8, zIndex: 20 }}>
        <Button variant='outline' onClick={togglePerson} className='text-[1.6rem] p-20 hover:cursor-pointer'>
          {showPerson ? "Esconder pessoa" : "Mostrar pessoa"}
        </Button>
        <Button variant="outline" onClick={captureCrop} className='text-[1.6rem] p-20 hover:cursor-pointer'>
          Recortar objeto
        </Button>
      </div>
      <div className="fixed right-20 top-20 bottom-20">
        {capturedLabels && capturedLabels.length > 0 && capturedLabels.map((c,index) => (
          <p className="text-right" key={index}>{c}</p>
        ))}
      </div>
    </div>
  );
}
