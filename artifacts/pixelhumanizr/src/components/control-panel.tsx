import { Upload, Cpu, Fingerprint, Scissors, Palette, Loader2, Zap } from 'lucide-react';
import { useState, useRef } from 'react';
import { getGetGalleryQueryKey } from '@workspace/api-client-react';
import { useQueryClient } from '@tanstack/react-query';
import { useToast } from '@/hooks/use-toast';
import { Button } from '@/components/ui/button';
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group';
import { Label } from '@/components/ui/label';
import { Checkbox } from '@/components/ui/checkbox';

interface UploadState {
  file: File | null;
  previewUrl: string | null;
}

export function ControlPanel({ onProcessed }: { onProcessed: (data: any) => void }) {
  const [upload, setUpload] = useState<UploadState>({ file: null, previewUrl: null });
  const [intensity, setIntensity] = useState<'gentle' | 'medium' | 'strong' | 'extreme'>('medium');
  const [options, setOptions] = useState({
    jitterEdges: true,
    addImperfections: false,
    varyShrading: false,
    breakSymmetry: true,
    handDither: false,
    // Advanced flags
    heavyEdgeJitter: false,
    strongDither: false,
    highImperfection: false,
    maxAsymmetry: false,
  });
  
  const [isPending, setIsPending] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setUpload({ file, previewUrl: URL.createObjectURL(file) });
    }
  };

  const handleDragOver = (e: React.DragEvent) => { e.preventDefault(); };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      setUpload({ file, previewUrl: URL.createObjectURL(file) });
    }
  };

  const handleProcess = async () => {
    if (!upload.file || isPending) return;

    const formData = new FormData();
    formData.append('file', upload.file);
    formData.append('intensity', intensity);
    Object.entries(options).forEach(([key, value]) => {
      formData.append(key, String(value));
    });

    setIsPending(true);
    try {
      const response = await fetch('/api/humanize', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({ error: 'Processing failed' }));
        throw new Error(err.error || `Server error ${response.status}`);
      }

      const data = await response.json();
      toast({
        title: "PROCESSING COMPLETE",
        description: "Humanization successful. AI signature eradicated.",
      });
      queryClient.invalidateQueries({ queryKey: getGetGalleryQueryKey() });
      onProcessed(data);
    } catch (err: any) {
      toast({
        title: "SYSTEM ERROR",
        description: err?.message || "Failed to process image.",
        variant: "destructive",
      });
    } finally {
      setIsPending(false);
    }
  };

  const intensityLevels = [
    { id: 'gentle',  label: 'Lvl 1: Gentle (Subtle)',      icon: <Cpu className="w-4 h-4" /> },
    { id: 'medium',  label: 'Lvl 2: Medium (Standard)',     icon: <Fingerprint className="w-4 h-4" /> },
    { id: 'strong',  label: 'Lvl 3: Strong (Aggressive)',   icon: <Scissors className="w-4 h-4" /> },
    { id: 'extreme', label: 'Lvl 4: Extreme (Max Attack)',  icon: <Zap className="w-4 h-4" />, highlight: true },
  ] as const;

  const baseFlags = [
    { id: 'jitterEdges',      label: 'Jitter Edges' },
    { id: 'addImperfections', label: 'Add Imperfections' },
    { id: 'varyShrading',     label: 'Vary Shading' },
    { id: 'breakSymmetry',    label: 'Break Symmetry' },
    { id: 'handDither',       label: 'Hand Dither' },
  ] as const;

  const advancedFlags = [
    { id: 'heavyEdgeJitter',  label: 'Heavy Edge Jitter',   desc: 'Wobble + 55% edge displacement' },
    { id: 'strongDither',     label: 'Strong Dither',        desc: 'Bayer + random + luma-weighted' },
    { id: 'highImperfection', label: 'High Imperfection',    desc: 'Missing pixels, wear, stray marks' },
    { id: 'maxAsymmetry',     label: 'Max Asymmetry',        desc: 'Aggressive L/R symmetry breaking' },
  ] as const;

  return (
    <div className="flex flex-col gap-6 border-2 border-primary bg-card p-4">
      {/* Upload Zone */}
      <div 
        className="border-2 border-dashed border-primary/50 bg-background/50 hover:bg-background/80 transition-colors cursor-pointer relative group flex flex-col items-center justify-center p-8 min-h-[200px]"
        onClick={() => fileInputRef.current?.click()}
        onDragOver={handleDragOver}
        onDrop={handleDrop}
      >
        <input 
          type="file" 
          ref={fileInputRef} 
          className="hidden" 
          accept="image/png, image/jpeg, image/gif, image/bmp"
          onChange={handleFileChange}
        />
        {upload.previewUrl ? (
          <div className="flex flex-col items-center gap-4 w-full">
            <img src={upload.previewUrl} alt="Preview" className="max-h-[200px] object-contain" style={{ imageRendering: 'pixelated' }} />
            <div className="font-mono text-xs text-primary bg-background border border-primary px-2 py-1">
              {upload.file?.name}
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-4 text-center">
            <div className="p-4 rounded-full bg-primary/10 text-primary group-hover:scale-110 transition-transform">
              <Upload className="w-8 h-8" />
            </div>
            <div>
              <p className="font-serif text-primary uppercase tracking-widest text-lg">Initialize Target</p>
              <p className="text-muted-foreground text-xs mt-2">Drag & Drop or click to browse</p>
            </div>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Intensity */}
        <div className="space-y-4">
          <h3 className="font-serif text-sm text-secondary uppercase border-b border-secondary/30 pb-2">Intensity Level</h3>
          <RadioGroup 
            value={intensity} 
            onValueChange={(val: any) => setIntensity(val)}
            className="flex flex-col gap-3"
          >
            {intensityLevels.map(lvl => (
              <div
                key={lvl.id}
                className={`flex items-center space-x-2 border p-2 hover:bg-muted/50 cursor-pointer ${
                  'highlight' in lvl && lvl.highlight
                    ? 'border-yellow-500/60 bg-yellow-500/5'
                    : 'border-border'
                }`}
              >
                <RadioGroupItem value={lvl.id} id={lvl.id} className="text-primary border-primary" />
                <Label htmlFor={lvl.id} className={`flex flex-1 items-center gap-2 cursor-pointer text-sm ${'highlight' in lvl && lvl.highlight ? 'text-yellow-400' : ''}`}>
                  {lvl.icon} {lvl.label}
                </Label>
              </div>
            ))}
          </RadioGroup>
        </div>

        {/* Algorithm Flags */}
        <div className="space-y-4">
          <h3 className="font-serif text-sm text-secondary uppercase border-b border-secondary/30 pb-2">Algorithm Flags</h3>
          <div className="flex flex-col gap-3">
            {baseFlags.map(opt => (
              <div key={opt.id} className="flex items-center space-x-2">
                <Checkbox 
                  id={opt.id} 
                  checked={options[opt.id]} 
                  onCheckedChange={(c) => setOptions(prev => ({ ...prev, [opt.id]: !!c }))}
                  className="border-primary data-[state=checked]:bg-primary data-[state=checked]:text-primary-foreground rounded-none"
                />
                <Label htmlFor={opt.id} className="text-sm font-mono cursor-pointer">{opt.label}</Label>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Advanced flags */}
      <div className="space-y-3 border border-yellow-500/30 bg-yellow-500/5 p-3">
        <h3 className="font-serif text-sm text-yellow-400 uppercase border-b border-yellow-500/30 pb-2 flex items-center gap-2">
          <Zap className="w-3.5 h-3.5" /> Advanced Attack Flags
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {advancedFlags.map(opt => (
            <div key={opt.id} className="flex items-start space-x-2">
              <Checkbox 
                id={opt.id} 
                checked={options[opt.id]} 
                onCheckedChange={(c) => setOptions(prev => ({ ...prev, [opt.id]: !!c }))}
                className="mt-0.5 border-yellow-500/60 data-[state=checked]:bg-yellow-500 data-[state=checked]:text-black rounded-none"
              />
              <div>
                <Label htmlFor={opt.id} className="text-sm font-mono cursor-pointer text-yellow-300">{opt.label}</Label>
                <p className="text-xs text-muted-foreground mt-0.5">{opt.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>

      <Button 
        onClick={handleProcess} 
        disabled={!upload.file || isPending}
        className={`w-full h-16 rounded-none font-serif text-xl tracking-widest relative overflow-hidden group ${
          intensity === 'extreme' ? 'bg-yellow-500 hover:bg-yellow-400 text-black' : 'hover:bg-primary/90'
        }`}
        variant="default"
      >
        {isPending ? (
          <span className="flex items-center gap-3">
            <Loader2 className="w-6 h-6 animate-spin" />
            <span className="animate-pulse">PROCESSING...</span>
          </span>
        ) : (
          <span className="flex items-center gap-3">
            {intensity === 'extreme' ? <Zap className="w-6 h-6 group-hover:scale-110 transition-transform" /> : <Palette className="w-6 h-6 group-hover:scale-110 transition-transform" />}
            {intensity === 'extreme' ? 'EXTREME HUMANIZE' : 'HUMANIZE'}
          </span>
        )}
      </Button>
    </div>
  );
}
