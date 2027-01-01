import { Popover } from '@base-ui/react/popover';
import { Component, ref } from '@expressive/mvc';
import { CircleQuestionMark, Info } from 'lucide-react';

/** The same help is available on hover, keyboard focus and touch. */
export class Help extends Component {
  title!: string;
  kind: 'field' | 'view' | 'about' = 'field';
  side?: 'top' | 'bottom';

  private trigger = ref<HTMLElement>();

  // Base UI must remove its focus guards synchronously as Tab leaves a popup.
  private readonly _popup = Popover.createHandle();

  // Hover leaves focus on the page. Listen only while the popup is mounted.
  private onPopup(element: HTMLDivElement | null) {
    if (!element) return;

    const close = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      // Restore focus from a link before closing so focus cannot reopen the popup.
      if (element.contains(document.activeElement))
        this.trigger.current?.focus({ preventScroll: true });
      this._popup.close();
    };

    window.addEventListener('keydown', close, true);
    return () => window.removeEventListener('keydown', close, true);
  }

  render() {
    const {
      trigger,
      title,
      kind,
      side,
      props: { children },
    } = this;
    const about = kind === 'about';
    return (
      <Popover.Root handle={this._popup}>
        <Popover.Trigger
          ref={trigger}
          className={about ? 'about' : 'help'}
          aria-label={title}
          openOnHover
          delay={60}
          closeDelay={100}
          onFocus={(e) => {
            if (!this._popup.isOpen && e.currentTarget.matches(':focus-visible'))
              this._popup.open(e.currentTarget.id);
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
            <Popover.Popup
              ref={this.onPopup}
              className={about ? 'info about-atlas' : 'info'}
              initialFocus={false}
              finalFocus={false}
            >
              <Popover.Title>{title}</Popover.Title>
              {children}
            </Popover.Popup>
          </Popover.Positioner>
        </Popover.Portal>
      </Popover.Root>
    );
  }
}
