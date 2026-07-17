import { Card, CardContent } from '@/components/ui/card';
import { AlertTriangle, Home } from 'lucide-react';
import { Link } from 'wouter';
import { Button } from '@/components/ui/button';

export default function NotFound() {
  return (
    <div className="min-h-screen w-full flex items-center justify-center p-4 bg-background pixel-grid">
      <Card className="w-full max-w-md mx-4 border-2 border-primary bg-card rounded-none">
        <CardContent className="pt-6 flex flex-col items-center text-center gap-4">
          <div className="p-4 bg-destructive/20 text-destructive border border-destructive">
            <AlertTriangle className="h-12 w-12" />
          </div>
          
          <div className="space-y-2">
            <h1 className="text-2xl font-serif text-destructive tracking-widest uppercase">
              404 // NOT FOUND
            </h1>
            <p className="text-sm text-muted-foreground font-mono">
              The requested memory sector could not be located.
              It may have been expunged or relocated.
            </p>
          </div>

          <Link href="/">
            <Button variant="outline" className="mt-4 rounded-none border-primary text-primary hover:bg-primary hover:text-primary-foreground font-mono uppercase tracking-widest">
              <Home className="w-4 h-4 mr-2" />
              Return to Workspace
            </Button>
          </Link>
        </CardContent>
      </Card>
    </div>
  );
}
