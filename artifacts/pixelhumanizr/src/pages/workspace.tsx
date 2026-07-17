import { useState } from 'react';
import { Terminal, Database } from 'lucide-react';
import { ControlPanel } from '@/components/control-panel';
import { BeforeAfterViewer } from '@/components/before-after';
import { PixelEditor } from '@/components/pixel-editor';
import { Gallery } from '@/components/gallery';

export default function Workspace() {
  const [activeItem, setActiveItem] = useState<any>(null);

  return (
    <div className="min-h-[100dvh] w-full flex flex-col p-4 md:p-8 gap-8 max-w-[1600px] mx-auto">
      {/* Header */}
      <header className="flex items-end justify-between border-b-4 border-primary pb-4">
        <div>
          <h1 className="text-3xl md:text-5xl font-serif text-primary tracking-tighter flex items-center gap-4">
            <Terminal className="w-8 h-8 md:w-12 md:h-12" />
            PIXEL_HUMANIZR_PRO
          </h1>
          <p className="text-muted-foreground mt-2 uppercase tracking-widest text-sm border-l-2 border-secondary pl-2">
            AI Signature Eradication Tool // v1.0.4
          </p>
        </div>
        <div className="hidden md:flex flex-col items-end text-xs text-primary/50 text-right">
          <div>SYS.STATUS: <span className="text-primary">ONLINE</span></div>
          <div>MEM.ALLOC: 1024MB</div>
          <div>DB.CONN: ESTABLISHED</div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Upload & Controls */}
        <div className="lg:col-span-4 flex flex-col gap-8">
          <ControlPanel onProcessed={(data) => setActiveItem(data)} />
          
          <div className="border border-border p-4 bg-card/50 text-xs text-muted-foreground">
            <h4 className="text-secondary font-serif uppercase mb-2">SYSTEM LOG</h4>
            <div className="font-mono space-y-1">
              <p>[SYS] Initialized workspace...</p>
              <p>[SYS] Awaiting image data...</p>
              {activeItem && <p className="text-primary">[PROC] Item {activeItem.id.substring(0,8)} humanized.</p>}
            </div>
          </div>
        </div>

        {/* Right Column: Viewers */}
        <div className="lg:col-span-8 flex flex-col gap-8">
          {activeItem ? (
            <>
              <div className="h-[400px]">
                <BeforeAfterViewer 
                  originalUrl={activeItem.originalUrl} 
                  processedUrl={activeItem.processedUrl} 
                />
              </div>
              <div className="h-[500px]">
                <PixelEditor imageUrl={activeItem.processedUrl} />
              </div>
            </>
          ) : (
            <div className="flex-1 min-h-[600px] border-2 border-border bg-card/30 flex items-center justify-center flex-col gap-4 text-muted-foreground p-8 text-center">
              <Database className="w-16 h-16 opacity-20" />
              <p className="font-serif text-xl tracking-widest">AWAITING INPUT</p>
              <p className="max-w-md">Upload a generated pixel art sprite in the control panel to begin the humanization protocol.</p>
            </div>
          )}
        </div>
      </main>

      {/* Gallery Section */}
      <section className="mt-8 border-t-2 border-border pt-8">
        <h2 className="font-serif text-2xl text-secondary mb-6 flex items-center gap-3 uppercase tracking-widest">
          <Database className="w-6 h-6" />
          Data Vault
        </h2>
        <Gallery />
      </section>
    </div>
  );
}
