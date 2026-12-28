import { Tooltip } from '@base-ui/react/tooltip';
import type { ComponentPropsWithRef, ReactElement } from 'react';

const hints = Tooltip.createHandle<string>();

/** Anchor the shared hint to the original HTML or SVG element. */
export function Hint({ label, children }: { label?: string; children: ReactElement }) {
  return <Tooltip.Trigger handle={hints} delay={0} payload={label} render={children} />;
}

/** Keep the native button and its disabled state, even when the hint is available. */
export function Action({ hint, ...props }: ComponentPropsWithRef<'button'> & { hint?: string }) {
  return (
    <Hint label={hint ?? props['aria-label']}>
      <button {...props} />
    </Hint>
  );
}

/** One popup for the entire explorer. Base UI keeps it in the viewport. */
export function ActionHint() {
  return (
    <Tooltip.Root handle={hints} disableHoverablePopup>
      {({ payload }) => (
        <Tooltip.Portal>
          <Tooltip.Positioner className="action-hint" sideOffset={6} collisionPadding={6}>
            <Tooltip.Popup role="tooltip">{payload}</Tooltip.Popup>
          </Tooltip.Positioner>
        </Tooltip.Portal>
      )}
    </Tooltip.Root>
  );
}
