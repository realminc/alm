/// <reference types="bun" />
declare module "*.css";
declare module "*.mp3" {
	const url: string;
	export default url;
}
declare module "*.svg" {
	const url: string;
	export default url;
}
