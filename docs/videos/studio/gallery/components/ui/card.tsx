// Customized shadcn/ui Card. Slot preserves the semantics of linked cards and articles.
import type {ComponentProps} from 'react';
import {Slot} from '@radix-ui/react-slot';
import {cn} from '@/lib/utils';

export function Card({asChild, className, ...props}: ComponentProps<'div'> & {asChild?: boolean}) {
  const Component = asChild ? Slot : 'div';
  return <Component data-slot="card" className={cn('text-card-foreground', className)} {...props} />;
}

export function CardTitle(props: ComponentProps<typeof Slot>) {
  return <Slot data-slot="card-title" {...props} />;
}

export function CardDescription({className, ...props}: ComponentProps<typeof Slot>) {
  return <Slot data-slot="card-description" className={cn('text-muted-foreground', className)} {...props} />;
}
