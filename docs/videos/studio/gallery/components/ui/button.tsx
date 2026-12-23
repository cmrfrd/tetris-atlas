// Customized shadcn/ui Button. The link variant inherits the gallery's type and spacing.
import type {ComponentProps} from 'react';
import {Slot} from '@radix-ui/react-slot';
import {cva, type VariantProps} from 'class-variance-authority';
import {cn} from '@/lib/utils';

const buttonVariants = cva('disabled:pointer-events-none disabled:opacity-50', {
  variants: {
    variant: {
      default: 'rounded-lg border border-border bg-primary px-3 py-2 text-primary-foreground',
      link: 'text-foreground underline underline-offset-[.22em] hover:text-muted-foreground',
    },
  },
  defaultVariants: {variant: 'default'},
});

export function Button({asChild, variant, className, ...props}:
  ComponentProps<'button'> & VariantProps<typeof buttonVariants> & {asChild?: boolean}) {
  const Component = asChild ? Slot : 'button';
  return <Component data-slot="button" className={cn(buttonVariants({variant}), className)} {...props} />;
}
