import { Tooltip } from '@base-ui/react/tooltip';
import type { ComponentPropsWithRef, ReactElement } from 'react';

const hints = Tooltip.createHandle<string>();

// A positive rest delay makes Base UI wait for mouse movement. A view switch can
// otherwise put the opposite control under a parked pointer and consume Escape.
const MOVE_HINT_MS = 40;

/** Anchor the shared hint to the original HTML or SVG element. */
export function Hint({
  label,
  children,
  waitForMove,
}: {
  label?: string;
  children: ReactElement;
  waitForMove?: boolean;
}) {
  return (
    <Tooltip.Trigger
      handle={hints}
      delay={waitForMove ? MOVE_HINT_MS : 0}
      payload={label}
      render={children}
    />
  );
}

/** Keep the native button and its disabled state, even when the hint is available. */
export function Action({
  hint,
  waitForMove,
  ...props
}: ComponentPropsWithRef<'button'> & { hint?: string; waitForMove?: boolean }) {
  return (
    <Hint label={hint ?? props['aria-label']} waitForMove={waitForMove}>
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
