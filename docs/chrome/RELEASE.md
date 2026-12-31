# Publish Cadence in the Chrome Web Store

For local installation, use the [extension instructions](../../extension/README.md). A public listing is a separate step.

## Release files

- Run `python3 scripts/package_extension.py` from the repository root. Upload **dist/Cadence-3.2.0.zip**. The manifest sits at the root. Do not upload the project repository, research data or older Stress-Estimator bundles.
- Use **extension/icons/icon128.png** for the store icon. The [example screenshot](example.png) shows the built-in sample. The [browser test](../../extension/README.md#build-and-verify-from-the-repository-root) creates three 1280 × 800 images under **dist/store/**.
- Host [privacy.html](../../extension/privacy.html) on a public HTTPS page. The file is self-contained and can be served directly as a static page. Verify that the link opens signed out and that the linked contact route is available. If using GitHub Pages, publish just the policy or an intentionally prepared website directory. No hosting is needed for inference.
- Review the [model and library credits](../../extension/assets/NOTICE.txt) and the rights to redistribute trained artifacts for your intended use. The project records a noncommercial share-alike license for SWELL-KW. The ZIP excludes source datasets. Confirm the intended distribution with the project team before publication.

## Suggested listing copy

**Cadence – Typing Stress Estimator**

Explore patterns in your English writing with a private check-in. Type a few sentences to see a text-based signal and a chart of the pauses between your keystrokes. The score falls into Low, Medium or High bands. Medium indicates a close call between the two training labels. Try the built-in examples to see how word choice influences the result.

You can also enable analysis for one web page at a time. After you pause, a toolbar badge summarizes recent estimates. View trends by day and time, keep site names hidden, or opt in to occasional break reminders.

Cadence runs on your device without an account. The extension keeps up to 30 days of estimates locally and does not save your writing. You can delete your history at any time.

Cadence is a student research project for self-reflection. Short typing samples are unreliable. Results cannot diagnose stress or replace professional advice.

## Privacy practices and review

**Single purpose** — Estimate stress-related patterns in English writing and typing rhythm for private self-reflection.

| Permission | Why Cadence uses it |
|---|---|
| activeTab | Identify the page the user selected and give temporary access after a toolbar action. |
| scripting | Start the bundled local analysis in the selected document when the user enables the switch. |
| storage | Keep estimates and preferences in the current profile, and temporary document identifiers in session storage. |
| alarms | Expire the toolbar reading and remove old estimates even if the user stops writing. |
| notifications (optional) | Offer break reminders only if enabled by the user. |

All executable code and model weights ship with the extension. No remote code, analytics, external inference, advertising, sale or transfer of user data. In the dashboard, review the categories covering typed website content and personal communications, user activity including keystrokes, inferred health-related information, and optional site history. Disclose local processing as well as storage. Check the actual form against the policy before certifying it.

**Reviewer instructions** — No sign-in required. Open Check-in, select Try a sample, then Clear. Type a short English paragraph, click Analyze and Save to history. On a regular website with a text area, open the toolbar popup and enable Analyze this page. Type at least 15 keys and eight English words within one burst, pause for one second, then check the badge. Reload to stop. To test reminders, enable Break reminders in Settings and select Send test. Delete the estimates from History.

## Submit

1. Register and configure the publisher account. Review [Chrome's preparation guide](https://developer.chrome.com/docs/webstore/prepare) and [store image specifications](https://developer.chrome.com/docs/webstore/images).
2. In the [developer dashboard](https://chrome.google.com/webstore/devconsole), add an item and upload the verified ZIP. For an existing item, upload the new version to that listing.
3. Complete the listing, [privacy fields](https://developer.chrome.com/docs/webstore/cws-dashboard-privacy), public policy URL and distribution settings. Choose an audience deliberately. An unlisted listing can be a good fit for a class demonstration.
4. Follow the [publication steps](https://developer.chrome.com/docs/webstore/publish) to submit for review. Approval and timing are controlled by Google. Increase the manifest version before later uploads and regenerate the ZIP.
