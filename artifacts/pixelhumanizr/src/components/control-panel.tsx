import { Upload, Cpu, Fingerprint, Scissors, Palette, Loader2 } from 'lucide-react';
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
  const [intensity, setIntensity] = useState<'gentle' | 'medium' | 'strong'>('medium');
  const [options, setOptions] = useState({
    jitterEdges: true,
    addImperfections: false,
    varyShrading: false,
    breakSymmetry: true,
    handDither: false
  });
  
  const [isPending, setIsPending] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setUpload({
        file,
        previewUrl: URL.createObjectURL(file)
      });
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      setUpload({
        file,
        previewUrl: URL.createObjectURL(file)
      });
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
      // Use native fetch — the generated hook serializes as JSON which breaks multipart
      const response = await fetch('/api/humanize', {
        method: 'POST',
        body: formData,
        // Do NOT set Content-Type; browser fills in multipart boundary automatically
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
            <img src={upload.previewUrl} alt="Preview" className="max-h-[200px] object-contain pixelated" style={{ imageRendering: 'pixelated' }} />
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
        <div className="space-y-4">
          <h3 className="font-serif text-sm text-secondary uppercase border-b border-secondary/30 pb-2">Intensity Level</h3>
          <RadioGroup 
            value={intensity} 
            onValueChange={(val: any) => setIntensity(val)}
            className="flex flex-col gap-3"
          >
            {[
              { id: 'gentle', label: 'Lvl 1: Gentle (Subtle)', icon: <Cpu className="w-4 h-4" /> },
              { id: 'medium', label: 'Lvl 2: Medium (Standard)', icon: <Fingerprint className="w-4 h-4" /> },
              { id: 'strong', label: 'Lvl 3: Strong (Aggressive)', icon: <Scissors className="w-4 h-4" /> },
            ].map(lvl => (
              <div key={lvl.id} className="flex items-center space-x-2 border border-border p-2 hover:bg-muted/50 cursor-pointer">
                <RadioGroupItem value={lvl.id} id={lvl.id} className="text-primary border-primary" />
                <Label htmlFor={lvl.id} className="flex flex-1 items-center gap-2 cursor-pointer text-sm">
                  {lvl.icon} {lvl.label}
                </Label>
              </div>
            ))}
          </RadioGroup>
        </div>

        <div className="space-y-4">
          <h3 className="font-serif text-sm text-secondary uppercase border-b border-secondary/30 pb-2">Algorithm Flags</h3>
          <div className="flex flex-col gap-3">
            {[
              { id: 'jitterEdges', label: 'Jitter Edges', state: options.jitterEdges },
              { id: 'addImperfections', label: 'Add Imperfections', state: options.addImperfections },
              { id: 'varyShrading', label: 'Vary Shading', state: options.varyShrading },
              { id: 'breakSymmetry', label: 'Break Symmetry', state: options.breakSymmetry },
              { id: 'handDither', label: 'Hand Dither', state: options.handDither },
            ].map(opt => (
              <div key={opt.id} className="flex items-center space-x-2">
                <Checkbox 
                  id={opt.id} 
                  checked={opt.state} 
                  onCheckedChange={(c) => setOptions(prev => ({ ...prev, [opt.id]: !!c }))}
                  className="border-primary data-[state=checked]:bg-primary data-[state=checked]:text-primary-foreground rounded-none"
                />
                <Label htmlFor={opt.id} className="text-sm font-mono cursor-pointer">{opt.label}</Label>
              </div>
            ))}
          </div>
        </div>
      </div>

      <Button 
        onClick={handleProcess} 
        disabled={!upload.file || isPending}
        className="w-full h-16 rounded-none font-serif text-xl tracking-widest relative overflow-hidden group hover:bg-primary/90"
        variant="default"
      >
        {isPending ? (
          <span className="flex items-center gap-3">
            <Loader2 className="w-6 h-6 animate-spin" />
            <span className="animate-pulse">PROCESSING...</span>
          </span>
        ) : (
          <span className="flex items-center gap-3">
            <Palette className="w-6 h-6 group-hover:scale-110 transition-transform" />
            HUMANIZE
          </span>
        )}
      </Button>
    </div>
  );
}
