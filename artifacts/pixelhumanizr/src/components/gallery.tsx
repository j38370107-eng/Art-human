import { useGetGallery, useDeleteGalleryItem, getGetGalleryQueryKey } from '@workspace/api-client-react';
import { useQueryClient } from '@tanstack/react-query';
import { Trash2, Download, Image as ImageIcon } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useToast } from '@/hooks/use-toast';
import { format } from 'date-fns';

export function Gallery() {
  const { data: items, isLoading } = useGetGallery();
  const deleteMutation = useDeleteGalleryItem();
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const handleDelete = (id: string) => {
    deleteMutation.mutate({ id }, {
      onSuccess: () => {
        toast({ title: 'RECORD EXPUNGED', description: 'Item removed from database.' });
        queryClient.invalidateQueries({ queryKey: getGetGalleryQueryKey() });
      }
    });
  };

  const handleDownload = (url: string, filename: string) => {
    const link = document.createElement('a');
    link.href = url;
    link.download = `humanized_${filename}`;
    link.target = '_blank';
    link.click();
  };

  if (isLoading) {
    return (
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4 animate-pulse">
        {[1, 2, 3, 4, 5, 6].map(i => (
          <div key={i} className="aspect-square bg-card border border-border" />
        ))}
      </div>
    );
  }

  if (!items || items.length === 0) {
    return (
      <div className="text-center py-12 border-2 border-dashed border-border text-muted-foreground flex flex-col items-center gap-4">
        <ImageIcon className="w-12 h-12 opacity-50" />
        <p className="font-serif">VAULT EMPTY</p>
        <p className="text-sm">Process images to populate the database.</p>
      </div>
    );
  }

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-4">
      {items.map(item => (
        <div key={item.id} className="group relative border border-border bg-card flex flex-col">
          <div className="aspect-square relative overflow-hidden bg-background">
            <div className="absolute inset-0 flex">
              <div className="w-1/2 overflow-hidden border-r border-border relative">
                <img 
                  src={item.originalUrl} 
                  alt="Original" 
                  className="absolute inset-0 w-full h-full object-cover opacity-50 filter grayscale" 
                  style={{ imageRendering: 'pixelated' }}
                />
              </div>
              <div className="w-1/2 overflow-hidden">
                <img 
                  src={item.processedUrl} 
                  alt="Processed" 
                  className="w-full h-full object-cover" 
                  style={{ imageRendering: 'pixelated', marginLeft: '-100%' }}
                />
              </div>
            </div>
            
            <div className="absolute top-2 left-2 flex gap-1">
              <span className="text-[10px] bg-background text-primary border border-primary px-1 uppercase">
                {item.intensity}
              </span>
            </div>

            {/* Hover Actions */}
            <div className="absolute inset-0 bg-background/80 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
              <Button 
                variant="outline" 
                size="icon" 
                className="rounded-none border-primary text-primary hover:bg-primary hover:text-primary-foreground"
                onClick={() => handleDownload(item.processedUrl, item.filename)}
              >
                <Download className="w-4 h-4" />
              </Button>
              <Button 
                variant="outline" 
                size="icon" 
                className="rounded-none border-destructive text-destructive hover:bg-destructive hover:text-destructive-foreground"
                onClick={() => handleDelete(item.id)}
                disabled={deleteMutation.isPending}
              >
                <Trash2 className="w-4 h-4" />
              </Button>
            </div>
          </div>
          <div className="p-2 text-xs font-mono truncate border-t border-border">
            {item.filename}
            <div className="text-muted-foreground text-[10px] mt-1">
              {format(new Date(item.createdAt), 'yyyy-MM-dd HH:mm')}
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
