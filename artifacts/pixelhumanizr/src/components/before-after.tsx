import { useState, useRef, useEffect } from 'react';
import { ZoomIn, ZoomOut, Maximize, Grid } from 'lucide-react';
import { Button } from '@/components/ui/button';

interface BeforeAfterViewerProps {
  originalUrl: string;
  processedUrl: string;
}

export function BeforeAfterViewer({ originalUrl, processedUrl }: BeforeAfterViewerProps) {
  const [zoom, setZoom] = useState(1);
  const [dividerPos, setDividerPos] = useState(50);
  const [showGrid, setShowGrid] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const isDragging = useRef(false);

  const updateDivider = (clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(clientX - rect.left, rect.width));
    setDividerPos((x / rect.width) * 100);
  };

  const startDrag = () => { isDragging.current = true; };
  const stopDrag  = () => { isDragging.current = false; };

  useEffect(() => {
    const onMouseMove = (e: MouseEvent) => { if (isDragging.current) updateDivider(e.clientX); };
    const onTouchMove = (e: TouchEvent) => {
      if (isDragging.current && e.touches[0]) {
        e.preventDefault();           // stop page scroll while dragging
        updateDivider(e.touches[0].clientX);
      }
    };
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup',   stopDrag);
    window.addEventListener('touchmove', onTouchMove, { passive: false });
    window.addEventListener('touchend',  stopDrag);
    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup',   stopDrag);
      window.removeEventListener('touchmove', onTouchMove);
      window.removeEventListener('touchend',  stopDrag);
    };
  }, []);

  const cycleZoom = () => {
    setZoom(z => z === 1 ? 2 : z === 2 ? 4 : 1);
  };

  return (
    <div className="flex flex-col gap-2 border-2 border-border bg-card p-4 h-full">
      <div className="flex justify-between items-center border-b border-border pb-2 mb-2">
        <h3 className="font-serif text-sm text-secondary uppercase">Analysis Viewer</h3>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={() => setShowGrid(!showGrid)} className={`rounded-none border-border ${showGrid ? 'bg-primary/20 text-primary' : ''}`}>
            <Grid className="w-4 h-4 mr-2" /> Grid
          </Button>
          <Button variant="outline" size="sm" onClick={cycleZoom} className="rounded-none border-border w-24">
            {zoom === 1 ? <Maximize className="w-4 h-4 mr-2" /> : zoom === 2 ? <ZoomIn className="w-4 h-4 mr-2" /> : <ZoomOut className="w-4 h-4 mr-2" />}
            {zoom * 100}%
          </Button>
        </div>
      </div>

      <div 
        ref={containerRef}
        className={`relative flex-1 overflow-hidden select-none cursor-crosshair bg-background flex items-center justify-center ${showGrid ? 'pixel-grid' : ''}`}
        style={{ minHeight: '400px' }}
      >
        <div 
          className="relative w-full h-full flex items-center justify-center"
          style={{ transform: `scale(${zoom})`, transformOrigin: 'center' }}
        >
          {/* Before Image (underneath) */}
          <img 
            src={originalUrl} 
            alt="Original" 
            className="absolute max-w-full max-h-full object-contain pointer-events-none"
            style={{ imageRendering: 'pixelated' }}
            crossOrigin="anonymous"
          />

          {/* After Image (clipped) */}
          <div 
            className="absolute inset-0 flex items-center justify-center pointer-events-none"
            style={{ clipPath: `inset(0 0 0 ${dividerPos}%)` }}
          >
            <img 
              src={processedUrl} 
              alt="Processed" 
              className="max-w-full max-h-full object-contain"
              style={{ imageRendering: 'pixelated' }}
              crossOrigin="anonymous"
            />
          </div>
        </div>

        {/* Divider */}
        <div 
          className="absolute top-0 bottom-0 w-6 cursor-col-resize z-10 flex items-center justify-center"
          style={{ left: `${dividerPos}%`, transform: 'translateX(-50%)' }}
          onMouseDown={(e) => { e.preventDefault(); startDrag(); }}
          onTouchStart={(e) => { e.preventDefault(); startDrag(); }}
        >
          <div className="w-1 h-full bg-primary absolute" />
          <div className="w-4 h-8 bg-primary border border-background flex items-center justify-center rounded-sm">
            <div className="w-0.5 h-4 bg-background opacity-50 mx-px" />
            <div className="w-0.5 h-4 bg-background opacity-50 mx-px" />
          </div>
        </div>
        
        {/* Labels */}
        <div className="absolute top-4 left-4 bg-background/80 border border-border px-2 py-1 text-xs font-mono z-20 pointer-events-none">
          AI GENERATED
        </div>
        <div className="absolute top-4 right-4 bg-primary/20 text-primary border border-primary px-2 py-1 text-xs font-mono z-20 pointer-events-none">
          HUMANIZED
        </div>
      </div>
    </div>
  );
}
