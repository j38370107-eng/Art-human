import { useState, useRef, useEffect, useCallback } from 'react';
import { Pencil, Eraser, Pipette, Download, Undo, Redo, RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/button';

interface PixelEditorProps {
  imageUrl: string;
}

type Tool = 'pencil' | 'eraser' | 'picker';
type Point = { x: number; y: number };

export function PixelEditor({ imageUrl }: PixelEditorProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [tool, setTool] = useState<Tool>('pencil');
  const [color, setColor] = useState('#00ff41');
  const [isDrawing, setIsDrawing] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [imageLoaded, setImageLoaded] = useState(false);
  
  // To support undo/redo, we'd store ImageData. Keeping it simple for now or implement basic version.
  const [history, setHistory] = useState<ImageData[]>([]);
  const [historyIdx, setHistoryIdx] = useState(-1);

  const colors = [
    '#000000', '#1a1c2c', '#5d275d', '#b13e53', '#ef7d57', '#ffcd75', '#a7f070', '#38b764',
    '#257179', '#29366f', '#3b5dc9', '#41a6f6', '#73eff7', '#f4f4f4', '#94b0c2', '#566c86',
    '#333c57', '#00ff41', '#ff3300'
  ];

  const loadImage = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      // Set canvas size to match image exact pixels
      canvas.width = img.width;
      canvas.height = img.height;
      
      // Draw base image
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      setImageLoaded(true);
      
      // Init history
      const initialData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      setHistory([initialData]);
      setHistoryIdx(0);
      
      // Auto-fit zoom
      if (containerRef.current) {
        const rect = containerRef.current.getBoundingClientRect();
        const scaleX = (rect.width - 40) / img.width;
        const scaleY = (rect.height - 40) / img.height;
        const fitScale = Math.max(1, Math.floor(Math.min(scaleX, scaleY)));
        setZoom(fitScale);
      }
    };
    img.src = imageUrl;
  }, [imageUrl]);

  useEffect(() => {
    loadImage();
  }, [loadImage]);

  const saveState = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    
    const newHistory = history.slice(0, historyIdx + 1);
    newHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (newHistory.length > 20) newHistory.shift(); // Keep last 20 states
    setHistory(newHistory);
    setHistoryIdx(newHistory.length - 1);
  };

  const undo = () => {
    if (historyIdx > 0) {
      const newIdx = historyIdx - 1;
      setHistoryIdx(newIdx);
      const ctx = canvasRef.current?.getContext('2d');
      if (ctx) ctx.putImageData(history[newIdx], 0, 0);
    }
  };

  const redo = () => {
    if (historyIdx < history.length - 1) {
      const newIdx = historyIdx + 1;
      setHistoryIdx(newIdx);
      const ctx = canvasRef.current?.getContext('2d');
      if (ctx) ctx.putImageData(history[newIdx], 0, 0);
    }
  };

  const getPointerPos = (e: React.MouseEvent | React.TouchEvent): Point | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    
    let clientX, clientY;
    if ('touches' in e) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    } else {
      clientX = (e as React.MouseEvent).clientX;
      clientY = (e as React.MouseEvent).clientY;
    }

    const x = Math.floor((clientX - rect.left) * (canvas.width / rect.width));
    const y = Math.floor((clientY - rect.top) * (canvas.height / rect.height));
    return { x, y };
  };

  const drawPixel = (pos: Point) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    if (tool === 'picker') {
      const pixel = ctx.getImageData(pos.x, pos.y, 1, 1).data;
      const hex = '#' + [0, 1, 2].map(x => pixel[x].toString(16).padStart(2, '0')).join('');
      setColor(hex);
      setTool('pencil');
      return;
    }

    ctx.fillStyle = color;
    if (tool === 'eraser') {
      // we could use clearRect for transparent, but let's assume we paint over or clear
      // If we want transparency:
      ctx.clearRect(pos.x, pos.y, 1, 1);
    } else {
      ctx.fillRect(pos.x, pos.y, 1, 1);
    }
  };

  const handlePointerDown = (e: React.MouseEvent | React.TouchEvent) => {
    const pos = getPointerPos(e);
    if (!pos) return;
    setIsDrawing(true);
    drawPixel(pos);
  };

  const handlePointerMove = (e: React.MouseEvent | React.TouchEvent) => {
    if (!isDrawing) return;
    const pos = getPointerPos(e);
    if (!pos) return;
    drawPixel(pos);
  };

  const handlePointerUp = () => {
    if (isDrawing && tool !== 'picker') {
      saveState();
    }
    setIsDrawing(false);
  };

  const handleDownload = () => {
    if (!canvasRef.current) return;
    const dataUrl = canvasRef.current.toDataURL('image/png');
    const link = document.createElement('a');
    link.download = `humanized_${Date.now()}.png`;
    link.href = dataUrl;
    link.click();
  };

  return (
    <div className="flex flex-col gap-2 border-2 border-border bg-card p-4 h-full">
      <div className="flex justify-between items-center border-b border-border pb-2 mb-2">
        <h3 className="font-serif text-sm text-secondary uppercase flex items-center gap-2">
          Manual Override
        </h3>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={undo} disabled={historyIdx <= 0} className="rounded-none border-border px-2">
            <Undo className="w-4 h-4" />
          </Button>
          <Button variant="outline" size="sm" onClick={redo} disabled={historyIdx >= history.length - 1} className="rounded-none border-border px-2">
            <Redo className="w-4 h-4" />
          </Button>
          <Button variant="outline" size="sm" onClick={loadImage} className="rounded-none border-border px-2 text-destructive border-destructive/50 hover:bg-destructive hover:text-destructive-foreground">
            <RefreshCw className="w-4 h-4" />
          </Button>
          <Button variant="default" size="sm" onClick={handleDownload} className="rounded-none">
            <Download className="w-4 h-4 mr-2" /> EXPORT
          </Button>
        </div>
      </div>

      <div className="flex flex-1 gap-4 overflow-hidden">
        {/* Toolbar */}
        <div className="flex flex-col gap-2 w-12 shrink-0">
          <Button 
            variant={tool === 'pencil' ? 'default' : 'outline'} 
            size="icon" 
            className="rounded-none w-10 h-10 border-border"
            onClick={() => setTool('pencil')}
            title="Pencil"
          >
            <Pencil className="w-4 h-4" />
          </Button>
          <Button 
            variant={tool === 'eraser' ? 'default' : 'outline'} 
            size="icon" 
            className="rounded-none w-10 h-10 border-border"
            onClick={() => setTool('eraser')}
            title="Eraser"
          >
            <Eraser className="w-4 h-4" />
          </Button>
          <Button 
            variant={tool === 'picker' ? 'default' : 'outline'} 
            size="icon" 
            className="rounded-none w-10 h-10 border-border"
            onClick={() => setTool('picker')}
            title="Color Picker"
          >
            <Pipette className="w-4 h-4" />
          </Button>

          <div className="w-10 h-10 border-2 border-border mt-2" style={{ backgroundColor: color }}>
            <input 
              type="color" 
              value={color} 
              onChange={(e) => setColor(e.target.value)}
              className="opacity-0 w-full h-full cursor-pointer"
            />
          </div>

          <div className="flex flex-wrap gap-1 mt-2">
            {colors.slice(0, 10).map(c => (
              <button
                key={c}
                className={`w-4 h-4 border ${color === c ? 'border-primary' : 'border-border'}`}
                style={{ backgroundColor: c }}
                onClick={() => setColor(c)}
              />
            ))}
          </div>
        </div>

        {/* Canvas Area */}
        <div 
          ref={containerRef}
          className="flex-1 bg-background relative overflow-auto border border-border pixel-grid flex items-center justify-center p-4"
        >
          {!imageLoaded && (
            <div className="text-muted-foreground animate-pulse">Awaiting data...</div>
          )}
          <canvas
            ref={canvasRef}
            className="cursor-crosshair shadow-lg"
            style={{ 
              imageRendering: 'pixelated', 
              width: canvasRef.current ? canvasRef.current.width * zoom : 'auto',
              height: canvasRef.current ? canvasRef.current.height * zoom : 'auto',
              display: imageLoaded ? 'block' : 'none'
            }}
            onMouseDown={handlePointerDown}
            onMouseMove={handlePointerMove}
            onMouseUp={handlePointerUp}
            onMouseLeave={handlePointerUp}
            onTouchStart={handlePointerDown}
            onTouchMove={handlePointerMove}
            onTouchEnd={handlePointerUp}
          />
        </div>
      </div>
      <div className="text-xs text-muted-foreground mt-2 text-right">
        Zoom: {zoom}x | {canvasRef.current?.width || 0}x{canvasRef.current?.height || 0}px
      </div>
    </div>
  );
}
