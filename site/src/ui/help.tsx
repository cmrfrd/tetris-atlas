import { Popover } from '@base-ui/react/popover';
import { Component } from '@expressive/mvc';
import { CircleQuestionMark, Info } from 'lucide-react';

/** The same help is available on hover, keyboard focus and touch. */
export class Help extends Component {
  title!: string;
  kind: 'field' | 'view' | 'about' = 'field';
  side?: 'top' | 'bottom';
  open = false;

  protected new() {
    this.get(({ open }) => {
      if (!open) return;
      // A hover-opened popover need not own focus.
      const close = (event: KeyboardEvent) => {
        if (event.key === 'Escape') {
          event.preventDefault();
          this.open = false;
        }
      };
      window.addEventListener('keydown', close, true);
      return () => window.removeEventListener('keydown', close, true);
    });
  }

  render() {
    const {
      open,
      title,
      kind,
      side,
      props: { children },
    } = this;
    const about = kind === 'about';
    return (
      <Popover.Root open={open} onOpenChange={(value) => (this.open = value)}>
        <Popover.Trigger
          className={about ? 'about' : 'help'}
          aria-label={title}
          openOnHover
          delay={60}
          closeDelay={100}
          onFocus={(e) => {
            if (e.target.matches(':focus-visible')) this.open = true;
          }}
        >
          {about ? <Info /> : <CircleQuestionMark />}
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Positioner
            side={side ?? (kind === 'field' ? 'top' : 'bottom')}
            align={kind === 'field' ? 'center' : 'end'}
            collisionAvoidance={
              kind === 'field' ? undefined : { align: 'shift', fallbackAxisSide: 'none' }
            }
            sideOffset={6}
            collisionPadding={10}
            className="popover"
          >
            <Popover.Popup className={about ? 'info about-atlas' : 'info'} initialFocus={false}>
              <Popover.Title>{title}</Popover.Title>
              {children}
            </Popover.Popup>
          </Popover.Positioner>
        </Popover.Portal>
      </Popover.Root>
    );
  }
}
